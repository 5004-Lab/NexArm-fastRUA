import { request, url } from '../research.js'
// Pin the published data version rather than silently replacing the case on a new run.
export const release = 'WLD-VLA-1797177770'
let study, photos
export function evidence() {
  if (!study)
    study = Promise.all(
      ['graph', 'predictions'].map((part) => request('agent-study', { id: release, epoch: 8, part })),
    )
      .then(([g, p]) => {
        const t = g.rows.find((r) => r.code === '03-0151-004' && r.split === 'train')
        const v = g.rows.find((r) => r.code === '07-0246-001' && r.split === 'validation')
        const prediction = p.rows.find((q) => q.code === v?.code)
        if (!t || !v || !prediction || p.corpus !== g.id || t.sha256 === v.sha256)
          throw Error('方法图的片段版本不符')
        return {
          t,
          v,
          p: prediction,
          labels: g.kinetic.primitives,
          train: g.rows.filter((r) => r.split === 'train'),
        }
      })
      .catch((e) => {
        study = null
        throw e
      })
  return study
}
function next(video, type) {
  return new Promise((resolve, reject) => {
    const controller = new AbortController(),
      cfg = { once: true, signal: controller.signal }
    const finish = (fn) => () => {
      clearTimeout(timer)
      controller.abort()
      fn()
    }
    const timer = setTimeout(finish(reject), 5500)
    video.addEventListener(type, finish(resolve), cfg)
    video.addEventListener('error', finish(reject), cfg)
  })
}
export function inputFrames(t) {
  if (photos) return photos
  photos = (async () => {
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.preload = 'metadata'
    const ready = next(video, 'loadedmetadata')
    video.src = url('video', { id: t.video })
    try {
      await ready
      const canvas = document.createElement('canvas')
      canvas.width = Math.min(video.videoWidth, 480)
      canvas.height = Math.round((canvas.width * video.videoHeight) / video.videoWidth)
      const ctx = canvas.getContext('2d'),
        out = []
      for (const k of [0, 21, 42, 63]) {
        const done = next(video, 'seeked')
        video.currentTime = t.times[k]
        await done
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
        out.push(canvas.toDataURL('image/jpeg', 0.95))
      }
      return out
    } finally {
      video.removeAttribute('src')
      video.load()
    }
  })().catch(() => {
    photos = null
    return []
  })
  return photos
}
