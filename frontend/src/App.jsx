import { Routes, Route, useLocation } from 'react-router-dom'
import { useEffect, useState } from 'react'
import Header from './components/Header'
import Footer from './components/Footer'
import UploadPage from './pages/UploadPage'
import AnalyticsPage from './pages/AnalyticsPage'
import HistoryPage from './pages/HistoryPage'
import LandingPage from './pages/LandingPage'
import { DEFAULT_LANG } from './i18n'

function App() {
  const location = useLocation()
  const isLanding = location.pathname === '/'
  const [lang, setLang] = useState(DEFAULT_LANG)

  useEffect(() => {
    const savedLang = localStorage.getItem('ui_lang')
    if (savedLang === 'uk' || savedLang === 'en') {
      setLang(savedLang)
    }
  }, [])

  const toggleLanguage = () => {
    const nextLang = lang === 'uk' ? 'en' : 'uk'
    setLang(nextLang)
    localStorage.setItem('ui_lang', nextLang)
  }

  return (
    <div className="min-h-screen flex flex-col bg-military-dark">
      {!isLanding && <Header lang={lang} onToggleLanguage={toggleLanguage} />}
      <main className={isLanding ? 'flex-grow h-screen' : 'flex-grow'}>
        <Routes>
          <Route path="/" element={<LandingPage lang={lang} onToggleLanguage={toggleLanguage} />} />
          <Route path="/analyze" element={<UploadPage lang={lang} />} />
          <Route path="/analytics" element={<AnalyticsPage lang={lang} />} />
          <Route path="/history" element={<HistoryPage lang={lang} />} />
        </Routes>
      </main>
      {!isLanding && <Footer lang={lang} />}
    </div>
  )
}

export default App

