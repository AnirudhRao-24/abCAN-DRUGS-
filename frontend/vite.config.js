import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const BACKEND_TARGET = process.env.VITE_API_BASE || 'http://127.0.0.1:8000'
const API_PROXY = {
  '/health': BACKEND_TARGET,
  '/model-info': BACKEND_TARGET,
  '/benchmarks': BACKEND_TARGET,
  '/structures': BACKEND_TARGET,
  '/pdb': BACKEND_TARGET,
  '/upload': BACKEND_TARGET,
  '/fetch-pdb': BACKEND_TARGET,
  '/optimize': BACKEND_TARGET,
  '/explain': BACKEND_TARGET,
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    port: 5173,
    proxy: API_PROXY,
  },
  preview: {
    host: true,
    port: 4173,
    proxy: API_PROXY,
  },
  build: {
    chunkSizeWarningLimit: 750,
    rolldownOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules/3dmol')) {
            return '3dmol';
          }
        },
      },
    },
  },
})
