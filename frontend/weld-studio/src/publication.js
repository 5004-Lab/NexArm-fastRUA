import { download } from './research.js'

// Output a 7.25 inch plate at 600 dpi, matching the study's Matplotlib exports.
export function pngResolution(bytes, dpi = 600) {
  const chunk = new Uint8Array(21)
  const view = new DataView(chunk.buffer)
  view.setUint32(0, 9)
  view.setUint32(4, 0x70485973)
  view.setUint32(8, Math.round(dpi / 0.0254))
  view.setUint32(12, Math.round(dpi / 0.0254))
  chunk[16] = 1
  let crc = 0xffffffff
  for (const byte of chunk.subarray(4, 17)) {
    crc ^= byte
    for (let i = 0; i < 8; i++) crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0)
  }
  view.setUint32(17, ~crc)
  const input = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const out = [bytes.slice(0, 8)]
  for (let i = 8; i < bytes.length; ) {
    const length = input.getUint32(i) + 12,
      kind = input.getUint32(i + 4)
    if (kind !== 0x70485973) out.push(bytes.slice(i, i + length))
    if (kind === 0x49484452) out.push(chunk)
    i += length
  }
  return new Blob(out, { type: 'image/png' })
}

export async function saveFigure(node, stem, ext) {
  const svg = node.querySelector('svg')
  if (!svg) throw Error('尚无图形可导出')
  const copy = svg.cloneNode(true)
  const box = svg.viewBox.baseVal
  copy.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
  copy.setAttribute('width', box.width)
  copy.setAttribute('height', box.height)
  for (const item of copy.querySelectorAll('[data-hover]')) item.remove()
  for (const el of [copy, ...copy.querySelectorAll('*')]) {
    for (const a of el.getAttributeNames()) if (a.startsWith('data-v-')) el.removeAttribute(a)
  }
  const serialized = new XMLSerializer().serializeToString(copy)
  const blob = new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' })
  if (ext === 'svg') {
    download(stem + '.svg', blob)
    return
  }
  const src = URL.createObjectURL(blob)
  try {
    const img = new Image()
    img.src = src
    await img.decode()
    const canvas = document.createElement('canvas')
    canvas.width = 4350
    canvas.height = Math.round((canvas.width * box.height) / box.width)
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#fff'
    ctx.fillRect(0, 0, canvas.width, canvas.height)
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
    const bitmap = await new Promise((resolve) => canvas.toBlob(resolve, 'image/png'))
    if (!bitmap) throw Error('PNG 生成失败，请导出 SVG')
    const bytes = new Uint8Array(await bitmap.arrayBuffer())
    download(stem + '.png', pngResolution(bytes))
  } finally {
    URL.revokeObjectURL(src)
  }
}
