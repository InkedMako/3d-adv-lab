import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tsconfigPaths from "vite-tsconfig-paths";
import { traeBadgePlugin } from 'vite-plugin-trae-solo-badge';

// https://vite.dev/config/
export default defineConfig({
  build: {
    sourcemap: 'hidden',
  },
  plugins: [
    react({
      babel: {
        plugins: [
          'react-dev-locator',
        ],
      },
    }),
    traeBadgePlugin({
      variant: 'dark',
      position: 'bottom-right',
      prodOnly: true,
      clickable: true,
      clickUrl: 'https://www.trae.ai/solo?showJoin=1',
      autoTheme: true,
      autoThemeTarget: '#root'
    }), 
    tsconfigPaths()
  ],
  server: {
    proxy: {
      '/api': {
        target: 'http://localhost:5000',
        changeOrigin: true,
      },
      '/files': {
        target: 'http://localhost:5000',
        changeOrigin: true,
      },
      '/viewer3d': {
        target: 'http://localhost:5000',
        changeOrigin: true,
      },
      '/viewer_data': {
        target: 'http://localhost:5000',
        changeOrigin: true,
      },
      '/outputs': {
        target: 'http://localhost:5000',
        changeOrigin: true,
      },
    },
  },
})
