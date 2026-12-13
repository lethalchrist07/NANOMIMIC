/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        // 70% Obsidian Black & Gunmetal Surface Architecture
        carbon: {
          DEFAULT: '#080A0D',
          black: '#080A0D',
          sidebar: '#0E1217',
          deep: '#050709',
        },
        graphite: {
          DEFAULT: '#171C22',
          surface: '#171C22',
          elevated: '#1E252D',
          hover: '#242C36',
        },
        // 20% Titanium Silver, Platinum & Steel Grey
        titanium: {
          light: '#E5E7EB',
          DEFAULT: '#AEB7C2',
          dark: '#8B929C',
        },
        platinum: {
          DEFAULT: '#E5E7EB',
          muted: '#C8CFD8',
        },
        steel: {
          DEFAULT: '#8B929C',
        },
        // 10% Emerald Accent + Legacy Aliases Mapped Cleanly
        emeraldAccent: {
          light: '#1ADBB3',
          DEFAULT: '#00C8A0',
          dark: '#008F72',
        },
        nvidia: {
          light: '#AEB7C2',
          bright: '#E5E7EB',
          highlight: '#00C8A0',
          DEFAULT: '#00C8A0',
          dark: '#008F72',
          dim: 'rgba(0, 200, 160, 0.12)',
          subtle: 'rgba(174, 183, 194, 0.08)',
          glow: 'rgba(0, 200, 160, 0.24)',
        },
        copper: {
          light: '#E5E7EB',
          highlight: '#AEB7C2',
          DEFAULT: '#00C8A0',
          dark: '#008F72',
          dim: 'rgba(0, 200, 160, 0.12)',
          subtle: 'rgba(174, 183, 194, 0.08)',
        },
        teal: {
          light: '#1ADBB3',
          DEFAULT: '#00C8A0',
          dark: '#008F72',
          dim: 'rgba(0, 200, 160, 0.12)',
          subtle: 'rgba(0, 200, 160, 0.06)',
        },
        dark: {
          bg: '#080A0D',
          surface: '#0E1217',
          card: '#171C22',
          elevated: '#1E252D',
          input: '#101419',
          border: '#272F38',
          cardHover: '#242C36',
          borderLight: '#36414E',
        },
        text: {
          primary: '#E5E7EB',
          secondary: '#AEB7C2',
          muted: '#8B929C',
        },
        status: {
          success: '#00C8A0',
          warning: '#FBBF24',
          error: '#FB7185',
        },
        telemetry: {
          green: '#00C8A0',
          teal: '#AEB7C2',
          copper: '#E5E7EB',
          amber: '#FBBF24',
          rose: '#FB7185',
        },
        obsidian: {
          800: '#1E252D',
          850: '#171C22',
          900: '#0E1217',
          950: '#080A0D',
        },
      },
      fontFamily: {
        display: ['"Space Grotesk"', 'Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', '"Segoe UI"', 'Roboto', 'Oxygen', 'Ubuntu', 'Cantarell', 'sans-serif'],
        mono: ['"JetBrains Mono"', '"Fira Code"', 'Consolas', '"Courier New"', 'monospace'],
      },
    },
  },
  plugins: [],
}
