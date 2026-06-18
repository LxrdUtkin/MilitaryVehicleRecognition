import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { UI_TEXT } from '../i18n'

const HistoryPage = ({ lang }) => {
  const [history, setHistory] = useState([])
  const [selectedImage, setSelectedImage] = useState(null)
  const t = UI_TEXT[lang]

  useEffect(() => {
    const savedHistory = JSON.parse(localStorage.getItem('tankHistory') || '[]')
    setHistory(savedHistory)
  }, [])

  const handleClearHistory = () => {
    if (window.confirm(t.history.clearConfirm)) {
      localStorage.removeItem('tankHistory')
      setHistory([])
    }
  }

  const formatDate = (dateString) => {
    const date = new Date(dateString)
    return date.toLocaleString(lang === 'uk' ? 'uk-UA' : 'en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit'
    })
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-6xl">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.5 }}
        className="flex justify-between items-center mb-8"
      >
        <div>
          <h1 className="text-4xl font-bold mb-2 text-text-light">{t.history.title}</h1>
          <p className="text-text-light/70 text-lg">
            {t.history.subtitle}
          </p>
        </div>
        {history.length > 0 && (
          <motion.button
            whileHover={{ scale: 1.05 }}
            whileTap={{ scale: 0.95 }}
            onClick={handleClearHistory}
            className="bg-red-600 hover:bg-red-700 text-text-light font-semibold py-2 px-4 rounded-lg transition-colors"
          >
            {t.history.clearHistory}
          </motion.button>
        )}
      </motion.div>

      {history.length > 0 ? (
        <div className="space-y-4">
          {history.map((entry, index) => (
            <motion.div
              key={index}
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.5, delay: index * 0.1 }}
              className="bg-military-gray rounded-lg p-6 border border-military-olive/30"
            >
              <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                <div>
                  <p className="text-text-light/70 text-sm mb-1">{t.history.equipmentType}</p>
                  <p className="text-xl font-bold text-military-olive">
                    {entry.tank_type || entry.prediction?.full_prediction || t.common.unknown}
                  </p>
                </div>
                <div>
                  <p className="text-text-light/70 text-sm mb-1">{t.common.confidence}</p>
                  <p className="text-xl font-semibold text-text-light">
                    {(((entry.confidence ?? entry.prediction?.overall_confidence) || 0) * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-text-light/70 text-sm mb-1">{t.common.date}</p>
                  <p className="text-text-light">
                    {formatDate(entry.timestamp)}
                  </p>
                </div>
                <div>
                  <p className="text-text-light/70 text-sm mb-1">{t.common.file}</p>
                  <p className="text-text-light truncate">
                    {entry.fileName || 'N/A'}
                  </p>
                </div>
              </div>

              {/* Кнопка для відображення зображення */}
              {entry.imagePreview && (
                <div className="mt-4 pt-4 border-t border-military-olive/20">
                  <motion.button
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.95 }}
                    onClick={() => setSelectedImage(entry.imagePreview)}
                    className="bg-military-olive hover:bg-military-olive/80 text-text-light font-semibold py-2 px-4 rounded-lg transition-colors flex items-center gap-2"
                  >
                    <span>🖼️</span>
                    <span>{t.history.viewImage}</span>
                  </motion.button>
                </div>
              )}

              {/* Probability breakdown */}
              <div className="mt-4 pt-4 border-t border-military-olive/20">
                <p className="text-text-light/70 text-sm mb-2">{t.common.probabilities}:</p>
                
                {/* Level 1 Probabilities */}
                {entry.probabilities?.level1 && (
                  <div className="mb-3">
                    <p className="text-text-light/60 text-xs mb-1">{t.history.level1}:</p>
                    <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
                      {Object.entries(entry.probabilities.level1)
                        .sort((a, b) => b[1] - a[1])
                        .map(([tankType, prob]) => (
                          <div
                            key={tankType}
                            className="flex justify-between items-center p-2 bg-military-dark rounded border border-military-olive/10"
                          >
                            <span className="text-text-light/70 text-xs">{tankType}:</span>
                            <span className="text-text-light text-xs font-semibold">
                              {typeof prob === 'number' ? (prob * 100).toFixed(1) : '0.0'}%
                            </span>
                          </div>
                        ))}
                    </div>
                  </div>
                )}
                
                {/* Level 2 Probabilities */}
                {entry.probabilities?.level2 && Object.keys(entry.probabilities.level2).length > 0 && (
                  <div>
                    <p className="text-text-light/60 text-xs mb-1">{t.history.level2}:</p>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                      {Object.entries(entry.probabilities.level2)
                        .sort((a, b) => b[1] - a[1])
                        .map(([modification, prob]) => (
                          <div
                            key={modification}
                            className="flex justify-between items-center p-2 bg-military-dark rounded border border-military-olive/10"
                          >
                            <span className="text-text-light/70 text-xs">{modification}:</span>
                            <span className="text-text-light text-xs font-semibold">
                              {typeof prob === 'number' ? (prob * 100).toFixed(1) : '0.0'}%
                            </span>
                          </div>
                        ))}
                    </div>
                  </div>
                )}
                
                {/* Fallback для старого формату */}
                {!entry.probabilities?.level1 && entry.probabilities && (
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                    {Object.entries(entry.probabilities)
                      .filter(([_, prob]) => typeof prob === 'number')
                      .sort((a, b) => b[1] - a[1])
                      .map(([tankType, prob]) => (
                        <div
                          key={tankType}
                          className="flex justify-between items-center p-2 bg-military-dark rounded border border-military-olive/10"
                        >
                          <span className="text-text-light/70 text-xs">{tankType}:</span>
                          <span className="text-text-light text-xs font-semibold">
                            {(prob * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                  </div>
                )}
              </div>
            </motion.div>
          ))}
        </div>
      ) : (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="text-center py-12"
        >
          <div className="text-6xl mb-4">📋</div>
          <p className="text-text-light/70 text-lg">
            {t.history.noHistory}
          </p>
        </motion.div>
      )}

      {/* Модальне вікно для перегляду зображення */}
      <AnimatePresence>
        {selectedImage && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4"
            onClick={() => setSelectedImage(null)}
          >
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              onClick={(e) => e.stopPropagation()}
              className="relative max-w-4xl max-h-[90vh] bg-military-gray rounded-lg border border-military-olive/30 p-4"
            >
              <button
                onClick={() => setSelectedImage(null)}
                className="absolute top-4 right-4 bg-military-gray-hover hover:bg-red-600 text-text-light rounded-full p-2 transition-colors z-10"
              >
                ✕
              </button>
              <img
                src={selectedImage}
                alt="Tank image"
                className="max-w-full max-h-[85vh] object-contain rounded-lg"
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

export default HistoryPage

