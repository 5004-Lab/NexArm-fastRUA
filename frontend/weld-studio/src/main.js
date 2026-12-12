import { createApp } from 'vue'
import './style.css'
import App from './App.vue'

// A tab may stay open across a Vite deployment.
window.addEventListener('vite:preloadError', (event) => {
  const last = Number(sessionStorage.getItem('weld-bundle-refresh') || 0)
  if (Date.now() - last > 60000) {
    event.preventDefault()
    sessionStorage.setItem('weld-bundle-refresh', String(Date.now()))
    location.reload()
  }
})
createApp(App).mount('#app')
