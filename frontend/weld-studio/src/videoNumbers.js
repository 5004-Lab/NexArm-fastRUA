// Keep the operator's original serial, including leading zeros. Never derive it
// from a position in a filtered list. The dataset ID remains the API key.
export function videoNumber(clip) {
  if (!clip) return ''
  const id = String(clip.id || '')
  const serial = clip.title?.trim().match(/^\d+/)?.[0]
  const folder = clip.folder?.trim().match(/^\d+/)?.[0]
  if (clip.dataset === 'teaching' && serial && folder) return folder + '-' + serial
  const archive = id.match(/^WLD-HMN-(\d+)-(\d+)$/)
  if (archive) return archive[1] + '-' + archive[2]
  return id.replace(/^WLD-(TEACH|UP)-/, '')
}

export function numberIndex(clips) {
  const numbers = new Map(),
    seen = new Set(),
    repeated = new Set()
  for (const clip of clips) {
    const number = videoNumber(clip)
    if (seen.has(number)) repeated.add(number)
    seen.add(number)
    numbers.set(clip.id, number)
  }
  for (const [id, n] of numbers) {
    if (repeated.has(n)) numbers.set(id, n + '-' + id)
  }
  return numbers
}

const order = new Intl.Collator('zh-CN', { numeric: true })
export const compareVideo = (a, b) =>
  order.compare(a.number, b.number) || a.number.localeCompare(b.number) || a.id.localeCompare(b.id)
