import { motion } from 'framer-motion'
import { useNavigate } from 'react-router-dom'
import { EQUIPMENT_DESCRIPTIONS, UI_TEXT } from '../i18n'
import ModelMetricsPanel from './ModelMetricsPanel'
import AllEquipmentSummary from './AllEquipmentSummary'

const ResultCard = ({ result, fileName, lang }) => {
  const navigate = useNavigate()
  const t = UI_TEXT[lang]
  const equipmentDescriptions = EQUIPMENT_DESCRIPTIONS[lang]

  const category = result.classification_target || 'tank'
  const isAllEquipmentRequest = category === 'all_equipment'
  const hasDetailedResults = Boolean(result.resnet50 || result.efficientnet || result.prediction)
  const showCoarseSummary = isAllEquipmentRequest && result.detected_equipment_type
  const effectiveCategory = isAllEquipmentRequest
    ? (result.detected_equipment_type || 'tank')
    : category
  const isTankLike = effectiveCategory === 'tank'
  const typeLabel = t.upload.equipmentType
  const primaryLabel = isTankLike ? t.upload.mainTankConfidence : t.upload.classConfidence

  // Підтримка як старого, так і нового формату відповіді
  // ResNet50 results
  const resnetResult = result.resnet50 || result.prediction || null
  const resnetTankType = resnetResult?.full_prediction || result.tank_type || 'Unknown'
  const resnetMainTank = resnetResult?.main_tank || resnetTankType.split(' ')[0]
  const resnetModification = resnetResult?.modification
  const resnetMainTankConfidence = resnetResult?.main_tank_confidence
  const resnetModificationConfidence = resnetResult?.modification_confidence
  const resnetOverallConfidence = resnetResult?.overall_confidence ?? result.confidence ?? 0
  
  // EfficientNet results
  const efficientnetResult = result.efficientnet || null
  const efficientnetTankType = efficientnetResult?.full_prediction || null
  const efficientnetMainTank = efficientnetResult?.main_tank || null
  const efficientnetModification = efficientnetResult?.modification
  const efficientnetMainTankConfidence = efficientnetResult?.main_tank_confidence
  const efficientnetModificationConfidence = efficientnetResult?.modification_confidence
  const efficientnetOverallConfidence = efficientnetResult?.overall_confidence ?? 0.0
  
  // Use ResNet50 for description (fallback to EfficientNet if ResNet50 not available)
  const mainTank = resnetMainTank || efficientnetMainTank || t.common.unknown
  const descriptionKey =
    equipmentDescriptions[mainTank]
      ? mainTank
      : (resnetTankType || efficientnetTankType || '').split(' ')[0]
  const description =
    equipmentDescriptions[descriptionKey] ||
    equipmentDescriptions[mainTank] ||
    t.analytics.missingDescription
  const handleShowDetails = () => {
    // Save result to localStorage for analytics page
    const history = JSON.parse(localStorage.getItem('tankHistory') || '[]')
    const newEntry = {
      ...result,
      fileName,
      imagePreview: result.imagePreview, // Зберігаємо preview зображення
      timestamp: new Date().toISOString()
    }
    history.unshift(newEntry)
    localStorage.setItem('tankHistory', JSON.stringify(history))
    
    navigate('/analytics', { state: { currentResult: result } })
  }

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.9 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.5 }}
      className="bg-military-gray rounded-lg p-6 border border-military-olive/30 mt-6"
    >
      <h2 className="text-2xl font-bold mb-4 text-text-light">{t.upload.analysisResults}</h2>

      <div className="space-y-4">
        {showCoarseSummary && <AllEquipmentSummary result={result} lang={lang} />}

        {hasDetailedResults && (
          <>
        {/* ResNet50 Results */}
        {resnetResult && (
          <div className="bg-military-dark rounded-lg p-4 border border-military-olive/20">
            <h3 className="text-lg font-semibold mb-3 text-military-olive">ResNet50 Prediction</h3>
            <div className="flex items-center justify-between mb-2">
              <span className="text-text-light/70">{typeLabel}:</span>
              <span className="text-2xl font-bold text-military-olive">{resnetTankType}</span>
            </div>
            {isTankLike && resnetModification && (
              <div className="flex items-center justify-between mb-2">
                <span className="text-text-light/70">{t.upload.modification}:</span>
                <span className="text-lg font-semibold text-text-light">{resnetModification}</span>
              </div>
            )}
            <div className="mt-3 pt-3 border-t border-military-olive/20 space-y-2">
              {resnetMainTankConfidence != null && (
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{primaryLabel}:</span>
                  <span className="text-lg font-semibold text-text-light">{(resnetMainTankConfidence * 100).toFixed(1)}%</span>
                </div>
              )}
              {isTankLike && resnetModificationConfidence != null && (
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{t.upload.modificationConfidence}:</span>
                  <span className="text-lg font-semibold text-text-light">{(resnetModificationConfidence * 100).toFixed(1)}%</span>
                </div>
              )}
              <div className="mt-3 pt-3 border-t border-military-olive/20 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{t.upload.overallConfidence}:</span>
                  <span className="text-lg font-semibold text-text-light">{(resnetOverallConfidence * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* EfficientNet Results */}
        {efficientnetResult && (
          <div className="bg-military-dark rounded-lg p-4 border border-blue-500/20">
            <h3 className="text-lg font-semibold mb-3 text-blue-400">EfficientNet Prediction</h3>
            <div className="flex items-center justify-between mb-2">
              <span className="text-text-light/70">{typeLabel}:</span>
              <span className="text-2xl font-bold text-blue-400">{efficientnetTankType}</span>
            </div>
            {isTankLike && efficientnetModification && (
              <div className="flex items-center justify-between mb-2">
                <span className="text-text-light/70">{t.upload.modification}:</span>
                <span className="text-lg font-semibold text-text-light">{efficientnetModification}</span>
              </div>
            )}
            <div className="mt-3 pt-3 border-t border-blue-500/20 space-y-2">
              {efficientnetMainTankConfidence != null && (
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{primaryLabel}:</span>
                  <span className="text-lg font-semibold text-text-light">{(efficientnetMainTankConfidence * 100).toFixed(1)}%</span>
                </div>
              )}
              {isTankLike && efficientnetModificationConfidence != null && (
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{t.upload.modificationConfidence}:</span>
                  <span className="text-lg font-semibold text-text-light">{(efficientnetModificationConfidence * 100).toFixed(1)}%</span>
                </div>
              )}
              <div className="mt-3 pt-3 border-t border-blue-500/20 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-text-light/70">{t.upload.overallConfidence}:</span>
                  <span className="text-lg font-semibold text-text-light">{(efficientnetOverallConfidence * 100).toFixed(1)}%</span>
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="bg-military-dark rounded-lg p-4 border border-military-olive/20">
          <p className="text-text-light/80 text-sm leading-relaxed">{description}</p>
        </div>
          </>
        )}

        {!showCoarseSummary && !hasDetailedResults && (
          <p className="text-text-light/60 text-sm">{t.upload.failedAnalyze}</p>
        )}

        <ModelMetricsPanel
          testMetrics={result.test_metrics}
          performance={result.performance}
          lang={lang}
        />

        <motion.button
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.95 }}
          onClick={handleShowDetails}
          className="w-full bg-military-olive hover:bg-military-olive/80 text-text-light font-semibold py-3 px-6 rounded-lg transition-colors"
        >
          {t.upload.showDetails}
        </motion.button>
      </div>
    </motion.div>
  )
}

export default ResultCard

