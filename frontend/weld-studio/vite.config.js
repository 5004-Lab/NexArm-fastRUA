import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  base: '/fastrua/rl/',
  build: { outDir: '../../nexarm_fastrua/web/studio', emptyOutDir: true, assetsDir: 'static' },
  server: {
    host: '127.0.0.1',
    proxy: {
      '^/fastrua/rl/(research/|weld3d.js|weld-three.js|project.js|project.css|methods.js|methods.css)': {
        target: 'http://127.0.0.1:13612',
        changeOrigin: true,
        configure(proxy) {
          proxy.on('proxyReq', (req) => req.setHeader('Origin', 'http://127.0.0.1:13612'))
        },
      },
    },
  },
})
