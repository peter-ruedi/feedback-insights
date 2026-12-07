import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In development the page calls /api/..., and Vite forwards it to the FastAPI
// server on port 8001. Same origin for the browser, so no CORS setup is needed
// locally. In production, set VITE_API_URL to the deployed API instead.
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    proxy: {
      '/api': {
        target: 'http://localhost:8001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
});
