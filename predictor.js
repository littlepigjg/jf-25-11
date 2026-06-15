const { EventEmitter } = require('events');

const DEFAULT_OPTIONS = {
  bufferDurationMs: 24 * 60 * 60 * 1000,
  sampleIntervalMs: 5 * 60 * 1000,
  predictionHorizonMs: 60 * 60 * 1000,
  predictionIntervalMs: 5 * 60 * 1000,
  confidenceLevel: 0.95,
  thresholds: {
    cpu: 80,
    memory: 80,
    disk: 90
  }
};

const T_VALUES = {
  0.90: { 5: 1.476, 10: 1.372, 20: 1.325, 30: 1.310, 60: 1.296, 120: 1.289, Infinity: 1.282 },
  0.95: { 5: 2.015, 10: 1.812, 20: 1.725, 30: 1.697, 60: 1.671, 120: 1.658, Infinity: 1.645 },
  0.99: { 5: 3.365, 10: 2.764, 20: 2.528, 30: 2.457, 60: 2.390, 120: 2.358, Infinity: 2.326 }
};

class TrendPredictor extends EventEmitter {
  constructor(options = {}) {
    super();
    this.options = { ...DEFAULT_OPTIONS, ...options };
    if (this.options.thresholds) {
      this.options.thresholds = { ...DEFAULT_OPTIONS.thresholds, ...this.options.thresholds };
    }

    this.dataBuffer = [];
    this.lastPredictionTime = 0;
    this.lastPredictionResult = null;
    this.predictionTimer = null;
    this.isRunning = false;

    this.predictionSteps = Math.round(this.options.predictionHorizonMs / this.options.predictionIntervalMs);
  }

  start() {
    if (this.isRunning) return;
    this.isRunning = true;

    this.predictionTimer = setInterval(() => {
      this.runPrediction();
    }, this.options.sampleIntervalMs);

    this.emit('started');
  }

  stop() {
    this.isRunning = false;
    if (this.predictionTimer) {
      clearInterval(this.predictionTimer);
      this.predictionTimer = null;
    }
    this.emit('stopped');
  }

  addDataPoint(data) {
    const point = {
      timestamp: new Date(data.timestamp).getTime(),
      date: new Date(data.timestamp),
      cpu: data.cpu.usage,
      memory: data.memory.usage,
      disk: data.disk.usage
    };

    this.dataBuffer.push(point);

    const cutoff = Date.now() - this.options.bufferDurationMs;
    while (this.dataBuffer.length > 0 && this.dataBuffer[0].timestamp < cutoff) {
      this.dataBuffer.shift();
    }

    this.emit('data-added', { bufferSize: this.dataBuffer.length });
  }

  runPrediction() {
    if (this.dataBuffer.length < 6) {
      this.emit('prediction-skipped', { reason: 'insufficient_data', count: this.dataBuffer.length });
      return null;
    }

    const now = Date.now();
    this.lastPredictionTime = now;

    const sampled = this._sampleData(this.dataBuffer, this.options.sampleIntervalMs);

    const isWeekend = new Date().getDay() === 0 || new Date().getDay() === 6;
    const dayType = isWeekend ? 'weekend' : 'weekday';

    const baselineData = this._getBaselineData(sampled, dayType);

    const allDataForFit = baselineData.length >= 6 ? baselineData : sampled;

    const metrics = ['cpu', 'memory', 'disk'];
    const predictions = {};
    const warnings = [];

    for (const metric of metrics) {
      const result = this._predictMetric(allDataForFit, metric);
      predictions[metric] = result;

      const threshold = this.options.thresholds[metric];
      for (let i = 0; i < result.values.length; i++) {
        if (result.upper[i] >= threshold) {
          const minutesAhead = (i + 1) * (this.options.predictionIntervalMs / 60000);
          warnings.push({
            metric,
            level: result.values[i] >= threshold ? 'critical' : 'warning',
            predictedValue: parseFloat(result.values[i].toFixed(2)),
            threshold,
            minutesAhead,
            message: `${this._metricLabel(metric)}预计在 ${minutesAhead} 分钟后达到 ${result.values[i].toFixed(1)}%，超过安全阈值 ${threshold}%`
          });
          break;
        }
      }
    }

    const predictionResult = {
      timestamp: new Date(now).toISOString(),
      dayType,
      dataPoints: allDataForFit.length,
      predictions,
      warnings,
      futureTimestamps: this._generateFutureTimestamps(now, this.predictionSteps, this.options.predictionIntervalMs)
    };

    this.lastPredictionResult = predictionResult;
    this.emit('prediction', predictionResult);

    if (warnings.length > 0) {
      this.emit('prediction-warnings', warnings);
    }

    return predictionResult;
  }

  _sampleData(buffer, intervalMs) {
    if (buffer.length === 0) return [];

    const sampled = [];
    const buckets = new Map();

    for (const point of buffer) {
      const bucketKey = Math.floor(point.timestamp / intervalMs) * intervalMs;
      if (!buckets.has(bucketKey)) {
        buckets.set(bucketKey, []);
      }
      buckets.get(bucketKey).push(point);
    }

    for (const [bucketKey, points] of buckets) {
      const avg = {
        timestamp: bucketKey,
        date: new Date(bucketKey),
        cpu: points.reduce((s, p) => s + p.cpu, 0) / points.length,
        memory: points.reduce((s, p) => s + p.memory, 0) / points.length,
        disk: points.reduce((s, p) => s + p.disk, 0) / points.length
      };
      sampled.push(avg);
    }

    sampled.sort((a, b) => a.timestamp - b.timestamp);
    return sampled;
  }

  _getBaselineData(data, dayType) {
    return data.filter(point => {
      const day = point.date.getDay();
      if (dayType === 'weekend') {
        return day === 0 || day === 6;
      } else {
        return day >= 1 && day <= 5;
      }
    });
  }

  _predictMetric(data, metric) {
    const values = data.map(d => d[metric]);
    const timestamps = data.map(d => d.timestamp);

    const regression = this._leastSquaresFit(timestamps, values);

    const lastTimestamp = timestamps[timestamps.length - 1];
    const predictedValues = [];
    const upperBounds = [];
    const lowerBounds = [];

    for (let i = 1; i <= this.predictionSteps; i++) {
      const futureTime = lastTimestamp + i * this.options.predictionIntervalMs;
      const xScaled = (futureTime - regression.xOffset) * regression.scaleX;
      const predicted = regression.interceptScaled + regression.slopeScaled * xScaled;
      predictedValues.push(predicted);

      const distFromMean = xScaled - regression.meanXScaled;
      const se = regression.stdError * Math.sqrt(
        1 / regression.n + distFromMean * distFromMean / regression.ssxxScaled
      );
      const tValue = this._getTValue(regression.n - 2, this.options.confidenceLevel);

      upperBounds.push(predicted + tValue * se);
      lowerBounds.push(predicted - tValue * se);
    }

    return {
      values: predictedValues,
      upper: upperBounds,
      lower: lowerBounds,
      regression: {
        slope: regression.slopePerStep,
        intercept: regression.interceptScaled,
        r2: regression.r2,
        stdError: regression.stdError,
        trend: regression.slopePerStep > 0 ? 'rising' : regression.slopePerStep < 0 ? 'falling' : 'stable'
      }
    };
  }

  _leastSquaresFit(xValues, yValues) {
    const n = xValues.length;
    if (n < 2) {
      return { slopePerStep: 0, interceptScaled: yValues[0] || 0, r2: 0, stdError: 0, n, meanXScaled: 0, ssxxScaled: 1, xOffset: 0, scaleX: 1, slopeScaled: 0 };
    }

    const xOffset = xValues[0];
    const scaleX = 1 / (5 * 60 * 1000);

    const xScaled = xValues.map(x => (x - xOffset) * scaleX);

    let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0, sumY2 = 0;
    for (let i = 0; i < n; i++) {
      sumX += xScaled[i];
      sumY += yValues[i];
      sumXY += xScaled[i] * yValues[i];
      sumX2 += xScaled[i] * xScaled[i];
      sumY2 += yValues[i] * yValues[i];
    }

    const meanXScaled = sumX / n;
    const meanY = sumY / n;

    const ssxxScaled = sumX2 - n * meanXScaled * meanXScaled;
    const ssyy = sumY2 - n * meanY * meanY;
    const ssxy = sumXY - n * meanXScaled * meanY;

    const slopeScaled = ssxxScaled !== 0 ? ssxy / ssxxScaled : 0;
    const interceptScaled = meanY - slopeScaled * meanXScaled;

    const r2 = ssyy !== 0 ? (ssxy * ssxy) / (ssxxScaled * ssyy) : 0;

    let sse = 0;
    for (let i = 0; i < n; i++) {
      const predicted = slopeScaled * xScaled[i] + interceptScaled;
      sse += (yValues[i] - predicted) * (yValues[i] - predicted);
    }

    const stdError = n > 2 ? Math.sqrt(sse / (n - 2)) : 0;

    const slopePerStep = slopeScaled;

    return {
      slopeScaled,
      interceptScaled,
      slopePerStep,
      r2: Math.max(0, Math.min(1, r2)),
      stdError,
      n,
      meanXScaled,
      ssxxScaled,
      xOffset,
      scaleX
    };
  }

  _getTValue(df, confidence) {
    const alpha = 1 - confidence;
    const tTable = T_VALUES[confidence] || T_VALUES[0.95];

    const thresholds = [5, 10, 20, 30, 60, 120, Infinity];
    let closestKey = Infinity;
    for (const t of thresholds) {
      if (df <= t) {
        closestKey = t;
        break;
      }
    }
    if (closestKey === Infinity) closestKey = Infinity;

    return tTable[closestKey] || tTable[Infinity];
  }

  _generateFutureTimestamps(baseTime, steps, intervalMs) {
    const timestamps = [];
    for (let i = 1; i <= steps; i++) {
      timestamps.push(new Date(baseTime + i * intervalMs).toISOString());
    }
    return timestamps;
  }

  _metricLabel(metric) {
    const labels = { cpu: 'CPU使用率', memory: '内存使用率', disk: '磁盘使用率' };
    return labels[metric] || metric;
  }

  getBufferStats() {
    return {
      size: this.dataBuffer.length,
      oldestTimestamp: this.dataBuffer.length > 0 ? this.dataBuffer[0].date.toISOString() : null,
      newestTimestamp: this.dataBuffer.length > 0 ? this.dataBuffer[this.dataBuffer.length - 1].date.toISOString() : null,
      durationMs: this.dataBuffer.length > 1
        ? this.dataBuffer[this.dataBuffer.length - 1].timestamp - this.dataBuffer[0].timestamp
        : 0
    };
  }

  getLastPrediction() {
    return this.lastPredictionResult;
  }

  updateThresholds(thresholds) {
    this.options.thresholds = { ...this.options.thresholds, ...thresholds };
  }
}

module.exports = TrendPredictor;
