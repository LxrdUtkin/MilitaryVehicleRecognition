import { motion } from 'framer-motion'
import { UI_TEXT } from '../i18n'

const formatPercent = (value) => `${(value * 100).toFixed(2)}%`

const formatMs = (value) => `${Number(value).toFixed(1)} ms`

const ModelMetricsPanel = ({ testMetrics, performance, lang }) => {
  const t = UI_TEXT[lang]
  const hasTestMetrics = testMetrics && (testMetrics.resnet50 || testMetrics.efficientnet)
  const hasPerformance =
    performance &&
    (performance.inference_time_ms != null || performance.avg_inference_time_ms != null)

  if (!hasTestMetrics && !hasPerformance) {
    return null
  }

  const renderModelRow = (modelKey, label, accentClass) => {
    const metrics = testMetrics?.[modelKey]
    if (!metrics) return null

    return (
      <div
        key={modelKey}
        className="bg-military-dark rounded-lg p-4 border border-military-olive/20"
      >
        <h4 className={`text-sm font-semibold mb-3 uppercase tracking-wide ${accentClass}`}>
          {label}
        </h4>
        <div className="grid grid-cols-2 gap-3 text-sm">
          <div>
            <span className="text-text-light/60">{t.upload.metricsAccuracy}</span>
            <p className="text-text-light font-semibold">{formatPercent(metrics.accuracy)}</p>
          </div>
          <div>
            <span className="text-text-light/60">{t.upload.metricsPrecision}</span>
            <p className="text-text-light font-semibold">{formatPercent(metrics.precision)}</p>
          </div>
          <div>
            <span className="text-text-light/60">{t.upload.metricsRecall}</span>
            <p className="text-text-light font-semibold">{formatPercent(metrics.recall)}</p>
          </div>
          <div>
            <span className="text-text-light/60">{t.upload.metricsF1}</span>
            <p className="text-text-light font-semibold">{formatPercent(metrics.f1_score)}</p>
          </div>
        </div>
      </div>
    )
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.15 }}
      className="bg-military-dark/80 rounded-lg p-4 border border-military-olive/30"
    >
      <h3 className="text-lg font-semibold mb-1 text-text-light">{t.upload.metricsTitle}</h3>
      <p className="text-text-light/60 text-xs mb-4">{t.upload.metricsSubtitle}</p>

      {hasPerformance && (
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mb-4">
          {performance.inference_time_ms != null && (
            <div className="rounded-lg bg-military-gray/80 p-3 border border-military-olive/20">
              <span className="text-text-light/60 text-sm">{t.upload.inferenceTime}</span>
              <p className="text-military-olive font-semibold text-lg">
                {formatMs(performance.inference_time_ms)}
              </p>
            </div>
          )}
          {performance.avg_inference_time_ms != null && (
            <div className="rounded-lg bg-military-gray/80 p-3 border border-military-olive/20">
              <span className="text-text-light/60 text-sm">{t.upload.avgInferenceTime}</span>
              <p className="text-military-olive font-semibold text-lg">
                {formatMs(performance.avg_inference_time_ms)}
              </p>
            </div>
          )}
        </div>
      )}

      {hasTestMetrics && (
        <div className="space-y-3">
          {renderModelRow('resnet50', 'ResNet50', 'text-military-olive')}
          {renderModelRow('efficientnet', 'EfficientNet', 'text-blue-400')}
        </div>
      )}
    </motion.div>
  )
}

export default ModelMetricsPanel
