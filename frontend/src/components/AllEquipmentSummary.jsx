import { motion } from 'framer-motion'
import { CATEGORY_LABELS, CLASSIFICATION_OPTIONS, UI_TEXT } from '../i18n'

const AllEquipmentSummary = ({ result, lang }) => {
  const t = UI_TEXT[lang]
  const categoryLabels = CATEGORY_LABELS[lang]
  const options = CLASSIFICATION_OPTIONS[lang]
  const detected = result.detected_equipment_type
  const ranking = result.all_equipment_ranking || []
  const supportedTypes = result.supported_types || []
  const confidence =
    result.coarse_prediction?.confidence ?? result.confidence ?? 0
  const isAmbiguous =
    result.coarse_prediction?.is_ambiguous ?? result.auto_detection?.is_ambiguous
  const quality =
    result.coarse_prediction?.quality ?? result.auto_detection?.quality

  const hasDetailed =
    Boolean(result.resnet50 || result.efficientnet) && !result.coarse_only
  const autoSelectedLabel = result.auto_selected_target
    ? options.find((o) => o.value === result.auto_selected_target)?.label
    : null

  if (!detected) {
    return null
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      className="bg-military-dark rounded-lg p-5 border border-military-olive/40"
    >
      <h3 className="text-lg font-semibold text-military-olive mb-1">
        {t.upload.allEquipmentTitle}
      </h3>
      <p className="text-text-light/60 text-xs mb-4">{t.upload.allEquipmentHint}</p>

      <div className="text-center mb-6 py-4 bg-military-gray/60 rounded-lg border border-military-olive/30">
        <p className="text-text-light/60 text-sm mb-1">{t.upload.detectedCategory}</p>
        <p className="text-3xl font-bold text-military-olive">
          {categoryLabels[detected] || detected}
        </p>
        <p className="text-text-light/70 mt-2">
          {t.upload.categoryConfidence}:{' '}
          <span className="font-semibold text-text-light">
            {(confidence * 100).toFixed(1)}%
          </span>
        </p>
        {isAmbiguous && (
          <p className="text-amber-400/90 text-xs mt-3 leading-relaxed">
            {t.upload.lowConfidenceHint}
          </p>
        )}
        {quality === 'low' && !isAmbiguous && (
          <p className="text-text-light/50 text-xs mt-2">{t.upload.qualityLow}</p>
        )}
        {hasDetailed && autoSelectedLabel && (
          <p className="text-military-olive/90 text-xs mt-3 leading-relaxed">
            {t.upload.autoSelectedMode}: <span className="font-semibold">{autoSelectedLabel}</span>
          </p>
        )}
      </div>

      {supportedTypes.length > 0 && !hasDetailed && (
        <div className="mb-5">
          <p className="text-text-light/60 text-xs mb-2">{t.upload.supportedTypesInCategory}</p>
          <div className="flex flex-wrap gap-2">
            {supportedTypes.map((name) => (
              <span
                key={name}
                className="px-2.5 py-1 rounded-md text-xs bg-military-gray border border-military-olive/25 text-text-light/90"
              >
                {name}
              </span>
            ))}
          </div>
          <p className="text-text-light/50 text-xs mt-2">{t.upload.noSpecificModelNote}</p>
        </div>
      )}

      {ranking.length > 1 && (
        <>
          <p className="text-text-light/60 text-xs mb-2">{t.upload.categoryRanking}</p>
          <div className="space-y-2">
            {ranking.map((entry, index) => (
              <div
                key={entry.category}
                className={`flex justify-between items-center p-2 rounded border text-sm ${
                  index === 0
                    ? 'bg-military-olive/20 border-military-olive/50'
                    : 'bg-military-gray/50 border-military-olive/15'
                }`}
              >
                <span className="text-text-light">
                  {categoryLabels[entry.category] || entry.category}
                </span>
                <span className="text-military-olive font-semibold">
                  {((entry.confidence ?? entry.score ?? 0) * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </motion.div>
  )
}

export default AllEquipmentSummary
