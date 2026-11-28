/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#040814',
          900: '#070d1f',
          800: '#0d1630',
          700: '#132043',
          600: '#1c2f60',
        },
        cyber: {
          cyan: '#06b6d4',
          blue: '#3b82f6',
          electric: '#38bdf8',
          emerald: '#10b981',
          amber: '#f59e0b',
          crimson: '#ef4444',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        glow: '0 0 24px rgba(56, 189, 248, 0.14)',
        'glow-danger': '0 0 24px rgba(239, 68, 68, 0.18)',
      },
    },
  },
  plugins: [],
}
