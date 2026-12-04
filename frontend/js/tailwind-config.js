tailwind.config = {
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
        mono: ['JetBrains Mono', 'monospace'],
      },
      colors: {
        obsidian: '#080809',
        sidebar: '#0C0C0E',
        surface: '#131316',
        surfaceHover: '#19191D',
        borderDark: '#202024',
        borderLight: '#2C2C32',
      },
      boxShadow: {
        keycap:
          '0 10px 25px -5px rgba(0, 0, 0, 0.9), 0 4px 10px -2px rgba(0, 0, 0, 0.8), inset 0 1px 1px rgba(255, 255, 255, 0.14)',
        'keycap-pressed':
          '0 2px 6px -1px rgba(0, 0, 0, 0.95), inset 0 1px 2px rgba(255, 255, 255, 0.08)',
        'mascot-glow': '0 0 60px -10px rgba(255, 255, 255, 0.09)',
      },
    },
  },
};
