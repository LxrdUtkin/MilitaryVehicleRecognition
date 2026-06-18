import { useCallback, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion } from 'framer-motion'
import axios from 'axios'
import { CLASSIFICATION_OPTIONS, UI_TEXT } from '../i18n'

const UploadCard = ({
  onPredictionComplete,
  lang,
  classificationTarget,
  setClassificationTarget,
}) => {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const t = UI_TEXT[lang]
  const options = CLASSIFICATION_OPTIONS[lang]

  const onDrop = useCallback((acceptedFiles) => {
    const selectedFile = acceptedFiles[0]
    if (selectedFile) {
      setFile(selectedFile)
      setError(null)
      
      // Create preview
      const reader = new FileReader()
      reader.onload = () => {
        setPreview(reader.result)
      }
      reader.readAsDataURL(selectedFile)
    }
  }, [])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png']
    },
    maxFiles: 1
  })

  const handleAnalyze = async () => {
    if (!file) return

    setLoading(true)
    setError(null)

    const formData = new FormData()
    formData.append('file', file)
    formData.append('classification_target', classificationTarget)

    try {
      const response = await axios.post('http://localhost:8000/predict', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      })

      onPredictionComplete(response.data, file.name, preview)
      setFile(null)
      setPreview(null)
    } catch (err) {
      setError(err.response?.data?.detail || t.upload.failedAnalyze)
      console.error('Prediction error:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    setFile(null)
    setPreview(null)
    setError(null)
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5 }}
      className="bg-gradient-to-br from-military-gray via-military-gray to-military-dark rounded-xl p-6 border border-military-olive/40 shadow-[0_0_35px_rgba(107,112,92,0.18)]"
    >
      <div className="flex flex-col gap-1 mb-6">
        <span className="text-xs uppercase tracking-[0.25em] text-military-olive/80">Тактичний режим</span>
        <h2 className="text-2xl font-bold text-text-light">{t.upload.uploadForClassification}</h2>
        <p className="text-sm text-text-light/65">{t.upload.chooseTarget}</p>
      </div>

      <div className="mb-5">
        <label htmlFor="classification-target" className="block mb-2 text-sm font-semibold text-text-light">
          {t.upload.whatClassify}
        </label>
        <select
          id="classification-target"
          value={classificationTarget}
          onChange={(event) => setClassificationTarget(event.target.value)}
          className="w-full bg-military-dark border border-military-olive/50 text-text-light rounded-lg px-4 py-3 outline-none transition focus:border-military-olive focus:ring-2 focus:ring-military-olive/25"
        >
          {options.map((option) => (
            <option key={option.value} value={option.value}>
              {option.label}
            </option>
          ))}
        </select>
      </div>

      {!preview ? (
        <div
          {...getRootProps()}
          className={`border-2 border-dashed rounded-lg p-12 text-center cursor-pointer transition-colors ${
            isDragActive
              ? 'border-military-olive bg-military-olive/15'
              : 'border-military-olive/50 hover:border-military-olive hover:bg-military-olive/8'
          }`}
        >
          <input {...getInputProps()} />
          <motion.div
            whileHover={{ scale: 1.05 }}
            className="flex flex-col items-center space-y-4"
          >
            <div className="text-6xl">🛰️</div>
            <div>
              <p className="text-text-light font-medium">
                {isDragActive ? t.upload.dropActive : t.upload.dropIdle}
              </p>
              <p className="text-text-light/60 text-sm mt-2">{t.upload.chooseFile}</p>
            </div>
          </motion.div>
        </div>
      ) : (
        <motion.div
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1 }}
          className="space-y-4"
        >
          <div className="relative">
            <img
              src={preview}
              alt="Preview"
              className="w-full h-64 object-contain rounded-lg border border-military-olive/30"
            />
            <button
              onClick={handleClear}
              className="absolute top-2 right-2 bg-military-gray-hover hover:bg-red-600 text-text-light rounded-full p-2 transition-colors"
            >
              ✕
            </button>
          </div>
          <div className="flex space-x-4">
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              onClick={handleAnalyze}
              disabled={loading}
              className="flex-1 bg-military-olive hover:bg-military-olive/80 text-text-light font-semibold py-3 px-6 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {loading ? t.upload.analyzing : t.upload.startAnalysis}
            </motion.button>
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              onClick={handleClear}
              className="bg-military-gray-hover hover:bg-military-gray text-text-light font-semibold py-3 px-6 rounded-lg transition-colors"
            >
              {t.common.clear}
            </motion.button>
          </div>
        </motion.div>
      )}

      {error && (
        <motion.div
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="mt-4 p-4 bg-red-900/30 border border-red-600/50 rounded-lg text-red-300"
        >
          {error}
        </motion.div>
      )}
    </motion.div>
  )
}

export default UploadCard

