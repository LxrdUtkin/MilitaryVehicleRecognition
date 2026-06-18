import { motion } from 'framer-motion'
import { UI_TEXT } from '../i18n'

const Footer = ({ lang }) => {
  const t = UI_TEXT[lang]
  return (
    <motion.footer
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ duration: 0.5, delay: 0.3 }}
      className="bg-military-gray border-t border-military-olive/30 py-4"
    >
      <div className="container mx-auto px-4 text-center text-text-light/70 text-sm">
        <p>{t.footer.text}</p>
      </div>
    </motion.footer>
  )
}

export default Footer

