// Preview-only crop. Return full framing for dark content, data overlays, or an
// uncertain boundary. Never transform media used for measurement or downloads.
export function blackMargins(rgba, width, height) {
  const cols = new Uint16Array(width)
  const rows = new Uint16Array(height)
  let peak = 0
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      const light = Math.max(rgba[i], rgba[i + 1], rgba[i + 2])
      peak = Math.max(peak, light)
      if (light > 6) {
        cols[x]++
        rows[y]++
      }
    }
  }
  if (peak < 32) return null
  function border(lines, span) {
    const n = lines.length
    const a = lines.findIndex((count) => count > 0)
    const b = n - 1 - lines.findLastIndex((count) => count > 0)
    if (Math.min(a, b) < 3 || Math.max(a, b) > n * 0.29 || Math.abs(a - b) > n * 0.02) return 0
    // A blank band must end in a sharp, full-width change on both sides.
    if (Math.min(lines[a + 1], lines[n - 2 - b]) < 0.3 * span) return 0
    return Math.min(a, b) / n
  }
  const x = border(cols, height),
    y = border(rows, width)
  return x || y ? { x, y } : null
}

export function previewSampler() {
  let ctx
  return (video) => {
    if (!video || video.readyState < 2 || !CSS.supports('object-view-box', 'inset(1%)')) return null
    if (!ctx) {
      const canvas = document.createElement('canvas')
      canvas.width = 256
      canvas.height = 192
      ctx = canvas.getContext('2d', { willReadFrequently: true })
    }
    if (!ctx) return null
    ctx.drawImage(video, 0, 0, 256, 192)
    return blackMargins(ctx.getImageData(0, 0, 256, 192).data, 256, 192)
  }
}
