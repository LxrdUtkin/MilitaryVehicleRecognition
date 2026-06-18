/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'military-dark': '#1b2b1b',
        'military-olive': '#6b705c',
        'military-gray': '#2d2f2d',
        'military-gray-hover': '#3f413f',
        'text-light': '#f8f9fa',
      },
      fontFamily: {
        'sans': ['Poppins', 'Inter', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}

