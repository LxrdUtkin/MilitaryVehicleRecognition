import { useState } from 'react'
import { motion } from 'framer-motion'
import UploadCard from '../components/UploadCard'
import ResultCard from '../components/ResultCard'
import { UI_TEXT } from '../i18n'

const UploadPage = ({ lang }) => {
  const [predictionResult, setPredictionResult] = useState(null)
  const [fileName, setFileName] = useState(null)
  const [classificationTarget, setClassificationTarget] = useState('tank')
  const t = UI_TEXT[lang]

  const handlePredictionComplete = (result, file, imagePreview) => {
    if (imagePreview) {
      result.imagePreview = imagePreview
    }
    if (result.auto_selected_target) {
      setClassificationTarget(result.auto_selected_target)
    }
    setPredictionResult(result)
    setFileName(file)
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-4xl">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="text-center mb-8 bg-military-gray/60 border border-military-olive/30 rounded-xl px-6 py-8 shadow-[0_0_30px_rgba(107,112,92,0.1)]"
      >
        <span className="inline-block mb-3 text-xs uppercase tracking-[0.35em] text-military-olive/80">
          {t.landing.title}
        </span>
        <h1 className="text-4xl font-bold mb-4 text-text-light">{t.upload.title}</h1>
        <p className="text-text-light/70 text-lg">
          {t.upload.description}
        </p>
      </motion.div>

      <UploadCard
        onPredictionComplete={handlePredictionComplete}
        lang={lang}
        classificationTarget={classificationTarget}
        setClassificationTarget={setClassificationTarget}
      />

      {predictionResult && (
        <ResultCard result={predictionResult} fileName={fileName} lang={lang} />
      )}
    </div>
  )
}

export default UploadPage

