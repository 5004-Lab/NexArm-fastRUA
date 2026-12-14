// Coordinates are typeset in a 1,440-unit artboard. All text stays editable in the exported SVG.
import { h } from 'vue'
export const ink = '#131a20',
  white = '#fff',
  blue = '#c4dcee',
  green = '#e7f1dd',
  peach = '#fde9d9',
  cream = '#fff7df',
  sky = '#eef5fa',
  gold = '#ffecac'
export const navy = '#155173',
  red = '#ad331a',
  state = ['#acd0ec', '#f9d882', '#f3a373', '#94bf82']
const face = "Arial,'Microsoft YaHei','Noto Sans CJK SC',sans-serif"
export const serif = "'Times New Roman','SimSun','Noto Serif CJK SC',serif"
export const G = (...children) => h('g', {}, children.flat(5).filter(Boolean))
export const box = (x, y, width, height, fill = white, stroke = ink, sw = 2, rx = 0, dash = '') =>
  h('rect', {
    x,
    y,
    width,
    height,
    fill,
    stroke,
    'stroke-width': sw,
    rx,
    'stroke-dasharray': dash || undefined,
  })
export const disc = (cx, cy, r, fill, stroke = ink, sw = 1.8) =>
  h('circle', { cx, cy, r, fill, stroke, 'stroke-width': sw })
export const path = (d, stroke = ink, sw = 2, fill = 'none', dash = '') =>
  h('path', {
    d,
    stroke,
    'stroke-width': sw,
    fill,
    'stroke-linejoin': 'round',
    'stroke-dasharray': dash || undefined,
  })
export const line = (x, y, u, v, c = ink, w = 2, dash = '') =>
  path('M' + x + ' ' + y + ' L' + u + ' ' + v, c, w, 'none', dash)
export const lst = (
  x,
  y,
  value,
  size = 22,
  weight = 400,
  fill = ink,
  anchor = 'middle',
  font = face,
  extras = {},
) =>
  h(
    'text',
    {
      x,
      y: y + size * 0.34,
      'text-anchor': anchor,
      'font-family': font,
      'font-size': size,
      'font-weight': weight,
      fill,
      ...extras,
    },
    String(value),
  )
export const math = (x, y, v, s = 24, c = ink) =>
  lst(x, y, v, s, 400, c, 'middle', serif, { 'font-style': 'italic' })
export const title = (x, y, v, s = 24, c = ink) => lst(x, y, v, s, 700, c)
export const left = (x, y, v, s = 22, w = 400, c = ink) => lst(x, y, v, s, w, c, 'start')
export const image = (src, x, y, width, height) =>
  src ? h('image', { x, y, width, height, href: src, preserveAspectRatio: 'xMidYMid meet' }) : null
export const arrow = (x, y, u, v, w = 2.2, c = ink, head = 11, dash = '') => {
  const l = Math.hypot(u - x, v - y),
    a = (Math.atan2(v - y, u - x) * 180) / Math.PI
  return h('g', { transform: 'translate(' + x + ' ' + y + ') rotate(' + a + ')' }, [
    line(0, 0, l - head * 0.65, 0, c, w, dash),
    path('M' + l + ' 0l-' + head + ' ' + head * 0.44 + 'v-' + head * 0.88 + 'Z', c, 1, c),
  ])
}
export const block = (x, y, u, v, width = 18) => {
  const l = Math.hypot(u - x, v - y),
    a = (Math.atan2(v - y, u - x) * 180) / Math.PI,
    b = Math.min(l * 0.5, width * 1.14)
  return h('g', { transform: 'translate(' + x + ' ' + y + ') rotate(' + a + ')' }, [
    path(
      [
        'M',
        0,
        -width / 2,
        'H',
        l - b,
        'V',
        -width,
        'L',
        l,
        0,
        l - b,
        width,
        'V',
        width / 2,
        'H',
        0,
        'Z',
      ].join(' '),
      '#39454b',
      1.9,
      '#acb3b7',
    ),
  ])
}
export const tag = (x, y, w, hh, text, fill = white, size = 22, weight = 500, c = ink) =>
  G(box(x, y, w, hh, fill, ink, 1.8, 7), lst(x + w / 2, y + hh / 2, text, size, weight, c))
export const dotbox = (x, y, w, hh, c, fill) => box(x, y, w, hh, fill, c, 2, 0, '10 7')
export const strip = (x, y, w, hh, label, fill) =>
  G(box(x, y, w, hh, fill, ink, 2), title(x + w / 2, y + hh / 2, label, 26))
export function shell(name, steps, hue, split = 704, cut = 526, H = 928) {
  return G(
    box(2, 2, 1436, H - 4),
    box(3, 3, 1434, 58, hue, 'none'),
    title(720, 31, name, 32),
    line(2, 61, 1438, 61),
    box(3, 108, split - 3, cut - 108, sky, 'none'),
    box(split, 108, 1437 - split, cut - 108, '#fdf9ee', 'none'),
    box(3, cut + 40, 1434, H - cut - 91, hue, 'none'),
    [107, cut, cut + 40, H - 51].map((y) => line(2, y, 1438, y, ink, 2, '12 7')),
    line(split, 61, split, cut, ink, 2, '12 7'),
    title(split / 2, 84, '步骤 1　' + steps[0], 25),
    title((1440 + split) / 2, 84, '步骤 2　' + steps[1], 25),
    title(720, H - 26, '步骤 3　' + steps[2], 26),
  )
}
export const fmt = (v, d = 3) => (Number.isFinite(v) ? v.toFixed(d) : '—')
export function grid(x, y, cell, matrix, decimals = 1, scale = false) {
  const n = matrix.length,
    mx = Math.max(...matrix.flat(), 0.00001)
  return G(
    matrix.map((r, i) =>
      G(
        math(x - 24, y + cell * (i + 0.5), 'S' + (i + 1), 20),
        math(x + cell * (i + 0.5), y - 18, 'S' + (i + 1), 20),
        r.map((v, j) => {
          const t = scale ? Math.sqrt(v / mx) : v / mx
          const hue =
            'rgb(' + [246 - 220 * t, 250 - 151 * t, 252 - 99 * t].map(Math.round).join(',') + ')'
          return G(
            box(x + j * cell, y + i * cell, cell, cell, hue, '#8097a8', 1),
            lst(
              x + (j + 0.5) * cell,
              y + (i + 0.5) * cell,
              fmt(v, decimals),
              cell >= 54 ? 19 : 16,
              400,
              t > 0.65 ? 'white' : ink,
            ),
          )
        }),
      ),
    ),
  )
}
export const ticks = (a, n = 3) =>
  Array.from({ length: n }, (_, i) => a[0] + ((a[1] - a[0]) * i) / (n - 1))
export const extent = (raw, pad = 0.12) => {
  const a = Math.min(...raw),
    b = Math.max(...raw),
    r = (b - a) * pad || 0.01
  return [a - r, b + r]
}
const coords = (a, b, k) => a + (b - a) * k
export function plot(
  x,
  y,
  w,
  H,
  lines,
  { xl = '', yl = '', xdom, ydom, xd = 2, yd = 2, invert = false, xt = 3, yt = 3, mark = false } = {},
) {
  const all = lines.flatMap((l) => l.data)
  if (!all.length) return null
  const X = xdom || extent(all.map((q) => q[0])),
    Y = ydom || extent(all.map((q) => q[1]))
  const U = (v) => coords(x, x + w, (v - X[0]) / (X[1] - X[0]))
  const V = (v) => coords(y + (invert ? 0 : H), y + (invert ? H : 0), (v - Y[0]) / (Y[1] - Y[0]))
  return G(
    box(x, y, w, H, white, 'none'),
    ticks(Y, yt).map((v) =>
      G(
        line(x, V(v), x + w, V(v), '#c5d1db', 1.3),
        line(x - 6, V(v), x, V(v), ink, 1.6),
        lst(x - 10, V(v), fmt(v, yd), 18, 400, ink, 'end'),
      ),
    ),
    ticks(X, xt).map((v) =>
      G(line(U(v), y + H, U(v), y + H + 6, ink, 1.6), lst(U(v), y + H + 20, fmt(v, xd), 18)),
    ),
    line(x, y, x, y + H),
    line(x, y + H, x + w, y + H),
    lst(x + w / 2, y + H + 45, xl, 20),
    yl
      ? h(
          'g',
          {
            transform: 'translate(' + (x - (yd === 3 ? 84 : 69)) + ' ' + (y + H / 2) + ') rotate(-90)',
          },
          [lst(0, 0, yl, 20)],
        )
      : null,
    lines.map(({ data, color, dash, width, points }) =>
      G(
        path(
          'M' + data.map((q) => fmt(U(q[0]), 2) + ' ' + fmt(V(q[1]), 2)).join('L'),
          color || '#0067a5',
          width || 3.1,
          'none',
          dash,
        ),
        points ? data.map(([a, b]) => disc(U(a), V(b), 2.7, white, color || navy, 1.6)) : null,
      ),
    ),
    mark && disc(U(mark[0]), V(mark[1]), 6.5, '#d95319', white, 1.8),
  )
}
export const sequence = (x, y, w, h, values, palette) =>
  G(
    values.map((j, i) =>
      box(x + (i * w) / values.length, y, w / values.length + 0.3, h, palette[j], 'none'),
    ),
    box(x, y, w, h, 'none', ink, 1.35),
  )
export function node(x, y, name, fill, r = 27) {
  return G(disc(x, y, r, fill, ink, 2), lst(x, y, name, 21, 600))
}
export function miniGraph(x, y, scale = 1) {
  const points = [
    [0, 60],
    [73, 18],
    [73, 102],
    [160, 7],
    [160, 64],
    [160, 119],
    [245, 63],
  ]
  const dots = ['片段', '模式', '情境', '动作', '边界', '相位', '意图']
  const colors = [white, blue, green, '#ffdc89', cream, '#d6e3bc', '#ffbf94']
  return h('g', { transform: 'translate(' + x + ' ' + y + ') scale(' + scale + ')' }, [
    ...[
      [0, 1],
      [0, 2],
      [1, 3],
      [2, 4],
      [2, 5],
      [4, 3],
      [3, 6],
    ].map(([a, b]) => {
      const [i, j] = points[a],
        [k, l] = points[b],
        d = Math.hypot(k - i, l - j)
      return arrow(i, j, k - (27 * (k - i)) / d, l - (27 * (l - j)) / d, 2.3, ink, 10)
    }),
    ...points.map(([a, b], i) => node(a, b, dots[i], colors[i], 26)),
  ])
}
