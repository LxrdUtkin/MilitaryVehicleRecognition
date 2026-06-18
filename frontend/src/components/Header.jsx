import { Link, useLocation } from 'react-router-dom'
import { motion } from 'framer-motion'
import { UI_TEXT } from '../i18n'

const Header = ({ lang, onToggleLanguage }) => {
  const location = useLocation()
  const t = UI_TEXT[lang]

  const navItems = [
    { path: '/', label: t.nav.home },
    { path: '/analyze', label: t.nav.analyze },
    { path: '/analytics', label: t.nav.analytics },
    { path: '/history', label: t.nav.history },
  ]

  return (
    <motion.header
      initial={{ y: -100 }}
      animate={{ y: 0 }}
      transition={{ duration: 0.5 }}
      className="bg-military-gray border-b border-military-olive/30"
    >
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <Link to="/" className="flex items-center space-x-2">
            <motion.div
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
            >
              <h1 className="text-2xl font-bold text-text-light">🎯 MilVision</h1>
            </motion.div>
          </Link>

          <div className="flex items-center gap-3">
            <motion.button
              whileHover={{ scale: 1.05 }}
              whileTap={{ scale: 0.95 }}
              onClick={onToggleLanguage}
              className="px-3 py-2 rounded-lg font-semibold border border-military-olive/60 text-text-light hover:bg-military-gray-hover transition-colors"
            >
              {t.langButton}
            </motion.button>
            <nav className="flex space-x-4">
            {navItems.map((item) => {
              const isActive = location.pathname === item.path
              return (
                <Link key={item.path} to={item.path}>
                  <motion.button
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.95 }}
                    className={`px-4 py-2 rounded-lg font-medium transition-colors ${
                      isActive
                        ? 'bg-military-olive text-text-light'
                        : 'text-text-light/70 hover:text-text-light hover:bg-military-gray-hover'
                    }`}
                  >
                    {item.label}
                  </motion.button>
                </Link>
              )
            })}
            </nav>
          </div>
        </div>
      </div>
    </motion.header>
  )
}

export default Header

