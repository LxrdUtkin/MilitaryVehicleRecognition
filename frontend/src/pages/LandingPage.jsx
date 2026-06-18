import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import { UI_TEXT } from '../i18n'

const LandingPage = ({ lang, onToggleLanguage }) => {
  const navigate = useNavigate()
  const [isStarting, setIsStarting] = useState(false)
  const t = UI_TEXT[lang]

  const handleStart = () => {
    setIsStarting(true)
    setTimeout(() => {
      navigate('/analyze')
    }, 650)
  }

  return (
    <div className="relative h-full min-h-screen w-full overflow-hidden">
      <img
        src="/military-bg.gif"
        alt=""
        aria-hidden="true"
        className="absolute inset-0 h-full w-full scale-110 object-cover"
        style={{ filter: 'blur(8px) saturate(0.7) hue-rotate(30deg)' }}
      />
      <div className="absolute inset-0 bg-gradient-to-br from-military-dark/90 via-[#1b2b1be8] to-military-dark/95" />
      <button
        onClick={onToggleLanguage}
        className="absolute right-6 top-6 z-20 rounded-lg border border-military-olive/70 bg-military-dark/60 px-3 py-2 text-text-light"
      >
        {t.langButton}
      </button>

      <motion.div
        initial={{ opacity: 0, y: 24 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7 }}
        className="relative z-10 flex h-full min-h-screen flex-col items-center justify-center px-6 text-center"
      >
        <span className="mb-4 text-xs uppercase tracking-[0.38em] text-military-olive/90">
          {t.landing.subtitle}
        </span>
        <h1 className="mb-5 text-5xl font-extrabold text-text-light md:text-6xl">{t.landing.title}</h1>
        <p className="mx-auto mb-10 max-w-2xl text-lg text-text-light/80">
          {t.landing.description}
        </p>

        <motion.button
          whileHover={{ scale: 1.05 }}
          whileTap={{ scale: 0.97 }}
          onClick={handleStart}
          disabled={isStarting}
          className="rounded-lg border border-military-olive bg-military-olive px-10 py-4 text-lg font-semibold text-text-light shadow-[0_0_24px_rgba(107,112,92,0.45)] transition hover:bg-military-olive/85 disabled:opacity-70"
        >
          {t.landing.start}
        </motion.button>
      </motion.div>

      <AnimatePresence>
        {isStarting && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="absolute inset-0 z-20 bg-military-dark"
          />
        )}
      </AnimatePresence>
    </div>
  )
}

export default LandingPage
