// A deterministic weak-label probe built from the currently exported motion dataset.
// Do not use label names, file names, IDs, OCR words or model decision reasons as inputs.
const zip = (n, f) => Array.from({ length: n }, (_, i) => f(i))
function coverage(items, a, b) {
  let length = 0,
    through = a
  for (const w of items) {
    const l = Math.max(w.start, through),
      r = Math.min(w.end, b)
    if (r > l) {
      length += r - l
      through = r
    }
    if (through >= b) break
  }
  return Math.min(1, length / (b - a))
}
export function align(row, source = {}) {
  const channels = [
    (source.windows || []).filter((w) => w.activity === '操作'),
    source.transcript || [],
    source.captions || [],
  ].map((c) => c.slice().sort((a, b) => a.start - b.start))
  const step = (row.end - row.start) / 8
  if (!Number.isFinite(step) || !(step > 0)) throw Error('片段时间无效')
  return zip(8, (j) =>
    channels.map((items) => coverage(items, row.start + j * step, row.start + (j + 1) * step)),
  )
}
