// Journal plate conventions shared across observation, modelling and evaluation.
// Each line owns its x coordinates. Missing measurements break a path.
export const colour = ['#0072bd', '#d95319', '#262e38', '#7e2f8e', '#9aaaba', '#77ac30', '#4dbeee']
export const pattern = ['', '12 4 2 4', '3 5', '10 5', '', '6 3', '2 3']
export function series(name, data, i = 0, options = {}) {
  return {
    name,
    data,
    color: colour[i % colour.length],
    dash: pattern[i % pattern.length],
    width: i === 0 ? 2.55 : 2.25,
    ...options,
  }
}
const finite = (p) => Array.isArray(p) && Number.isFinite(p[0]) && Number.isFinite(p[1])
const good = (x) => (Math.abs(x) < 1e-11 ? 0 : x)
export function graduations(data, axis, bounds, n, integer = false) {
  let lo = Infinity,
    hi = -Infinity
  for (const s of data)
    for (const p of s.data)
      if (finite(p)) {
        lo = Math.min(lo, p[axis])
        hi = Math.max(hi, p[axis])
      }
  if (!Number.isFinite(lo)) {
    lo = 0
    hi = 1
  }
  const pad = lo === hi ? (Math.abs(lo) || 1) * 0.12 : (hi - lo) * (axis ? 0.12 : 0.045)
  lo = bounds?.[0] ?? lo - pad
  hi = bounds?.[1] ?? hi + pad
  if (!(lo < hi)) {
    lo -= 0.1
    hi += 0.1
  }
  const exponent = Math.floor(Math.log10(Math.max(Math.abs(hi), Math.abs(lo))))
  const exp = exponent <= -3 || exponent >= 4 ? exponent : 0
  const div = 10 ** exp,
    aim = (hi - lo) / div / n
  const power = 10 ** Math.floor(Math.log10(aim))
  const steps = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((f) => power * f)
  const best = steps.reduce((a, b) => (Math.abs(a - aim) < Math.abs(b - aim) ? a : b))
  const gap = integer ? Math.max(1, Math.round(best)) : best
  let prec = 0
  while (prec < 8 && Math.abs(+gap.toFixed(prec) - gap) > gap * 1e-6) prec++
  const ticks = []
  const first = Math.ceil(lo / div / gap - 1e-8),
    last = Math.floor(hi / div / gap + 1e-8)
  for (let i = first; i <= last && ticks.length < 30; i++) {
    const val = good(i * gap)
    ticks.push({ value: val * div, label: val.toFixed(prec).replace('-', '−') })
  }
  return { lo, hi, exp, ticks }
}
export function layout(panel, w, h, compact) {
  const list = panel.lines.map((s, i) => ({ ...series(s.name, s.data, i), ...s }))
  let x = graduations(list, 0, panel.domain, panel.integer ? 7 : compact ? 4.25 : 7, panel.integer)
  if (panel.xticks) x.ticks = panel.xticks
  const lower = (panel.bars || []).flatMap(([a, b, c]) => [
    [a, b],
    [a, c],
  ])
  for (const s of list) for (const [x, a, b] of s.band || []) lower.push([x, a], [x, b])
  let y = graduations([...list, { data: lower }], 1, panel.limits, 4.5)
  const longest = Math.max(3, ...y.ticks.map((t) => t.label.length))
  const left = Math.max(compact ? 75 : 82, 43 + longest * 8.7)
  const right = w - (compact ? 20 : 28),
    bottom = h - (compact ? 54 : 62),
    top = panel.title ? 35 : 22
  if (panel.equal) {
    const perPixel = Math.max((x.hi - x.lo) / (right - left), (y.hi - y.lo) / (bottom - top))
    const expand = (range, span) => [
      (range.lo + range.hi - span * perPixel) / 2,
      (range.lo + range.hi + span * perPixel) / 2,
    ]
    x = graduations(list, 0, expand(x, right - left), compact ? 4 : 7)
    y = graduations(list, 1, expand(y, bottom - top), 4)
  }
  const X = (v) => left + ((right - left) * (v - x.lo)) / (x.hi - x.lo)
  const Y = (v) => bottom - ((bottom - top) * (v - y.lo)) / (y.hi - y.lo)
  const paths = list.map((s) => {
    let prev = false,
      path = ''
    const pts = []
    for (const p of s.data) {
      if (!finite(p)) {
        prev = false
        continue
      }
      const a = +X(p[0]).toFixed(2),
        b = +Y(p[1]).toFixed(2)
      pts.push([a, b])
      path += (prev ? 'L' : 'M') + a + ' ' + b
      prev = true
    }
    const band = s.band?.length
      ? 'M' +
        [
          ...s.band.map(([x, l]) => [X(x), Y(l)]),
          ...s.band
            .slice()
            .reverse()
            .map(([x, , h]) => [X(x), Y(h)]),
        ]
          .map((p) => p.join(','))
          .join('L') +
        'Z'
      : ''
    return { ...s, pts, path, band }
  })
  return { ...panel, x, y, X, Y, paths, left, right, top, bottom }
}
export const channelTitles = ['纵向推进', '横向摆动', '法向高度', '工作角', '前进角']
export const units = ['s / mm', 'd / mm', 'h / mm', 'α / °', 'β / °']
export function channels(sets, extra = {}) {
  return channelTitles.map((title, j) => ({
    title,
    xlabel: 'Time / s',
    ylabel: units[j],
    ...extra,
    lines: sets.map(({ name, q, duration, length, style }) =>
      series(
        name,
        q.map((p, i) => [(i / (q.length - 1)) * duration, p[j] * (j < 3 ? length : 180 / Math.PI)]),
        style,
      ),
    ),
  }))
}
export const projections = (sets, labels = ['X', 'Y', 'Z']) =>
  [
    [0, 1],
    [0, 2],
    [1, 2],
  ].map(([a, b]) => ({
    title: labels[a] + '–' + labels[b] + ' 投影',
    xlabel: labels[a] + ' / mm',
    ylabel: labels[b] + ' / mm',
    lines: sets.map((s) => ({ ...s, data: s.data.map((p) => [p[a], p[b]]) })),
  }))
