import { score, avg } from './forecast.js'

const cache = new Map()
export async function fetchHead(s) {
  if (!s?.id || !/^WLD-VLA-\d+$/.test(s.id) || s.status !== 'complete') return null
  const url = '/fastrua/rl/static/direction-v2/' + s.id + '.json'
  if (!cache.has(url)) {
    cache.set(
      url,
      fetch(url)
        .then((r) => {
          if (r.status === 404) return null
          if (!r.ok) throw Error('方向解码器加载失败')
          return r.json()
        })
        .catch((err) => {
          cache.delete(url)
          throw err
        }),
    )
  }
  const h = await cache.get(url)
  if (!h) return null
  if (
    h.schema !== 'direction-v2' ||
    h.id !== s.id ||
    h.corpus !== s.corpus ||
    h.graph !== s.graph ||
    h.epoch !== s.epoch ||
    (s.prior && h.prior !== s.prior)
  )
    throw Error('方向解码器的训练版本不匹配')
  return h
}

// Mirror learning/directional.py for browser inference on prefixes, never on a reference.
const isTrack = (p) =>
  Array.isArray(p) &&
  p.length === 32 &&
  p.every((a) => Array.isArray(a) && a.length === 2 && a.every(Number.isFinite))
export function decode(h, name, x, raw = null) {
  const w = h[name]?.weights
  if (
    !isTrack(x) ||
    (raw !== null && !isTrack(raw)) ||
    w?.length !== 32 ||
    !w.every((a) => a.length === h.scales.length && a.every(Number.isFinite))
  )
    throw Error('方向解码输入或权重无效')
  const last = x[31]
  const features = h.scales.map((k) => last.map((v, j) => avg(x.slice(-k).map((p) => p[j])) - v))
  const delta = w.map((row) =>
    last.map((_, j) => row.reduce((z, v, k) => z + v * features[k][j], 0)),
  )
  let dot = 0,
    power = 0
  if (raw)
    delta.forEach((row, i) =>
      row.forEach((a, j) => {
        const b = raw[i][j] - last[j]
        dot += a * b
        power += a * a + b * b
      }),
    )
  const gate = power ? Math.max(0, dot / power) : 0
  const pred = delta.map((row, i) =>
    row.map((a, j) => last[j] + (1 - gate) * a + (raw ? gate * (raw[i][j] - last[j]) : 0)),
  )
  return { pred, gate }
}
export function diagnose(h, refs, p) {
  if (!h || !refs.length || p.id !== h.id || p.corpus !== h.corpus || p.rows.length !== refs.length)
    return null
  const paths = refs.map(({ code, xy }, i) => {
    const r = p.rows[i],
      x = xy.slice(0, 32)
    if (code !== r.code || !isTrack(r.independent) || !isTrack(r.off) || !isTrack(r.pred))
      throw Error('缺少同窗预测')
    return {
      base: { pred: r.pred },
      control: { pred: r.independent },
      masked: { pred: r.off },
      hold: { pred: Array(32).fill(x[31]) },
      single: decode(h, 'single', x, r.pred),
      geometry: decode(h, 'plain', x),
      noGraph: decode(h, 'plain', x, r.independent),
      noLinks: decode(h, 'plain', x, r.pred),
      noPrior: decode(h, 'selected', x, r.off),
      linked: decode(h, 'linked', x, r.pred),
      selected: decode(h, 'selected', x, r.pred),
    }
  })
  const summarize = (key) => {
    const rows = paths.map((d, i) => {
      const { pred, gate } = d[key],
        r = refs[i],
        x = r.xy[31],
        gt = r.xy.slice(32)
      const end = pred[31].map((v, j) => v - x[j])
      const forward = end[0] * (gt[31][0] - x[0]) + end[1] * (gt[31][1] - x[1]) > 0
      const travel = (pts) =>
        pts.reduce((v, t, k) => {
          const a = pts[k - 1] || x
          return v + Math.hypot(t[0] - a[0], t[1] - a[1])
        }, 0)
      return {
        code: r.code,
        origin: r.sha256,
        pred,
        gate,
        end,
        forward,
        travel: travel(pred),
        refTravel: travel(gt),
        ...score(pred, gt),
      }
    })
    const mean = (k) => avg(rows.map((r) => r[k]))
    const origins = [...new Set(rows.map((r) => r.origin))]
    const macro = avg(origins.map((o) => avg(rows.filter((r) => r.origin === o).map((r) => r.ade))))
    return {
      rows,
      ade: mean('ade'),
      fde: mean('fde'),
      delta: mean('delta'),
      macro,
      travel: mean('travel'),
      refTravel: mean('refTravel'),
      count: rows.filter((r) => r.forward).length,
    }
  }
  return Object.fromEntries(Object.keys(paths[0]).map((k) => [k, summarize(k)]))
}
