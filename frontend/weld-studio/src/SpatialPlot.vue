<script setup>
import { ref, computed } from 'vue'
import { fmt, inks } from './research.js'
const props = defineProps({
  traces: { type: Array, required: true },
  index: { type: Number, default: 0 },
  axes: { type: Array, default: () => ['X (mm)', 'Y (mm)', 'Z (mm)'] },
  scale: { type: Array, default: () => [1, 1, 1] },
  mode: { type: String, default: 'iso' },
  axis: Array,
  root: Array,
  showTool: Boolean,
  pixels: Boolean,
})
const az = ref(-34),
  el = ref(27),
  zoom = ref(1),
  pan = ref([0, 0]),
  override = ref(null)
const angles = computed(
  () =>
    override.value ||
    (props.mode === 'top'
      ? [0, 89.995]
      : props.mode === 'front'
        ? [0, 0.005]
        : props.mode === 'side'
          ? [-89.995, 0.005]
          : [az.value, el.value]),
)
function reset() {
  az.value = -34
  el.value = 27
  pan.value = [0, 0]
  zoom.value = 1
  override.value = null
}
defineExpose({ reset })
const points = computed(() => props.traces.flatMap((t) => t.data))
const box = computed(() => {
  const steps = [],
    bounds = [],
    ticks = []
  const coords = [0, 1, 2].map((i) => points.value.map((p) => p[i]))
  const lows = coords.map((a) => Math.min(...a)),
    highs = coords.map((a) => Math.max(...a))
  const factor = Math.max(...lows.map((v, i) => (highs[i] - v) * props.scale[i]), 0.0001)
  for (let i = 0; i < 3; i++) {
    const a = lows[i],
      b = highs[i],
      center = (a + b) / 2
    const needed = Math.max((b - a) * 1.12, (factor * (i === 2 ? 0.25 : 0.28)) / props.scale[i])
    const aim = needed / (i === 2 ? 4 : 5),
      ten = 10 ** Math.floor(Math.log10(aim))
    const step = [1, 2, 2.5, 5, 10].map((v) => v * ten).find((v) => v >= aim) ?? ten * 10
    const lo = Math.floor((center - needed / 2) / step + 1e-6) * step
    const hi = Math.ceil((center + needed / 2) / step - 1e-6) * step
    const n = Math.round((hi - lo) / step)
    bounds.push([lo, hi])
    ticks.push(Array.from({ length: n + 1 }, (_, j) => lo + j * step))
    steps.push(step)
  }
  return { bounds, ticks, steps, factor }
})
const cos = (a) => Math.cos((a * Math.PI) / 180),
  sin = (a) => Math.sin((a * Math.PI) / 180)
const basis = computed(() => {
  const [a, e] = angles.value
  return [
    [cos(a), sin(a) * sin(e), sin(a) * cos(e)],
    [-sin(a), cos(a) * sin(e), cos(a) * cos(e)],
    [0, -cos(e), sin(e)],
  ]
})
const vertices = computed(() =>
  Array.from({ length: 8 }, (_, k) => [0, 1, 2].map((j) => box.value.bounds[j][(k >> j) & 1])),
)
const project = computed(() => {
  const b = basis.value,
    scale = props.scale
  const uv = (p) => [0, 1].map((k) => p.reduce((s, v, i) => s + v * b[i][k] * scale[i], 0))
  const all = vertices.value.map(uv)
  const x = all.map((p) => p[0]),
    y = all.map((p) => p[1])
  const ox = (Math.min(...x) + Math.max(...x)) / 2,
    oy = (Math.min(...y) + Math.max(...y)) / 2
  const a =
    zoom.value *
    Math.min(760 / (Math.max(...x) - Math.min(...x)), 385 / (Math.max(...y) - Math.min(...y)))
  return (p) => {
    const [u, v] = uv(p)
    return [475 + pan.value[0] + (u - ox) * a, 240 + pan.value[1] + (v - oy) * a]
  }
})
const far = computed(() => basis.value.map((a) => (a[2] >= 0 ? 0 : 1)))
function at(index, side) {
  return box.value.bounds[index][side]
}
function corner(i, v, j, w, k, u) {
  const a = []
  a[i] = v
  a[j] = w
  a[k] = u
  return a
}
const xy = (p) => p.map((x) => +x.toFixed(2)).join(',')
const line = (l) => l.map((p) => xy(project.value(p))).join(' ')
const surfaces = computed(() => {
  const faces = []
  for (let k = 0; k < 3; k++) {
    const i = (k + 1) % 3,
      j = (k + 2) % 3
    const P = (a, b) => corner(i, a, j, b, k, at(k, far.value[k]))
    const poly = [
      [0, 0],
      [0, 1],
      [1, 1],
      [1, 0],
    ].map(([a, b]) => P(at(i, a), at(j, b)))
    const grid = []
    for (const v of box.value.ticks[i]) grid.push([P(v, at(j, 0)), P(v, at(j, 1))])
    for (const v of box.value.ticks[j]) grid.push([P(at(i, 0), v), P(at(i, 1), v)])
    faces.push({
      poly: line(poly),
      grid: grid.map(line),
      opacity: Math.min(1, Math.abs(basis.value[k][2]) * 12),
    })
  }
  return faces
})
const axes = computed(() => {
  const arr = []
  const center = [475 + pan.value[0], 240 + pan.value[1]]
  const occupied = []
  for (const k of [2, 0, 1]) {
    if (Math.abs(basis.value[k][2]) > 0.998) continue
    const i = (k + 1) % 3,
      j = (k + 2) % 3
    const variants = []
    for (const [l, r] of [
      [0, 0],
      [0, 1],
      [1, 0],
      [1, 1],
    ]) {
      const pt = (x) => project.value(corner(i, at(i, l), j, at(j, r), k, x))
      const [p, q] = box.value.bounds[k].map(pt)
      let dx = q[0] - p[0],
        dy = q[1] - p[1]
      const size = Math.hypot(dx, dy)
      let u = -dy / size,
        v = dx / size
      const mid = [(q[0] + p[0]) / 2, (q[1] + p[1]) / 2]
      if ((mid[0] - center[0]) * u + (mid[1] - center[1]) * v < 0) {
        u *= -1
        v *= -1
      }
      const distance = (mid[0] - center[0]) * u + (mid[1] - center[1]) * v
      const score = distance * 10 + (k === 2 ? -u : v) * 5 - (k === 0 ? 0 : 1)
      variants.push({ pt, size, p, q, mid, u, v, score, angle: (Math.atan2(dy, dx) * 180) / Math.PI })
    }
    const { pt, size, p, q, mid, u, v, angle } = variants.sort((a, b) => b.score - a.score)[0]
    const shift = (p, n) => [p[0] + u * n, p[1] + v * n]
    const ticks = []
    for (const x of box.value.ticks[k]) {
      const pos = pt(x),
        label = shift(pos, 19 + Math.abs(u) * 5)
      if (occupied.some((pt) => Math.abs(pt[0] - label[0]) < 39 && Math.abs(pt[1] - label[1]) < 18))
        continue
      occupied.push(label)
      ticks.push({ x: +x.toFixed(4), line: xy(pos) + ' ' + xy(shift(pos, 6)), label })
    }
    const leg = shift(mid, Math.abs(u) > 0.8 ? 55 : 47)
    const deg = angle > 90 ? angle - 180 : angle < -90 ? angle + 180 : angle
    arr.push({
      i: k,
      edge: xy(p) + ' ' + xy(q),
      ticks,
      tr: `translate(${xy(leg)}) rotate(${deg})`,
      name: props.axes[k],
    })
  }
  return arr
})
const paths = computed(() => props.traces.map((r) => ({ ...r, pts: line(r.data) })))
const head = computed(() => props.traces.at(-1)?.data[props.index])
const point = computed(() => (head.value ? project.value(head.value) : null))
const basisLines = computed(() => {
  if (!head.value) return []
  return [0, 1, 2].map((k) => {
    const p = head.value.slice()
    p[k] = at(k, far.value[k])
    return line([head.value, p])
  })
})
const arrow = computed(() => {
  if (!head.value || !props.axis?.[props.index]) return null
  return line([
    head.value,
    head.value.map(
      (v, j) => v + (props.axis[props.index][j] * box.value.factor * 0.11) / props.scale[2],
    ),
  ])
})
let handle
function begin(e) {
  e.currentTarget.setPointerCapture(e.pointerId)
  handle = [e.clientX, e.clientY, ...angles.value, ...pan.value, e.shiftKey]
}
function move(e) {
  if (!handle) return
  const [x, y, a, b, u, v, shift] = handle
  if (shift) {
    pan.value = [u + e.clientX - x, v + e.clientY - y]
    return
  }
  override.value = [a + (e.clientX - x) * 0.42, Math.max(-85, Math.min(85, b + (e.clientY - y) * 0.38))]
}
function wheel(e) {
  if (!e.ctrlKey && !e.metaKey) return
  e.preventDefault()
  zoom.value = Math.max(0.5, Math.min(4, zoom.value * Math.exp(-0.0018 * e.deltaY)))
}
</script>
<template>
  <div class="space-figure graphic">
    <svg
      viewBox="0 0 960 554"
      font-family="Arial,Microsoft YaHei,sans-serif"
      fill="#192f42"
      font-size="17"
      role="img"
      aria-label="正交投影三维轨迹，可拖动旋转，双击重置"
      @pointerdown="begin"
      @pointermove="move"
      @pointerup="handle = null"
      @pointercancel="handle = null"
      @wheel="wheel"
      @dblclick="reset"
    >
      <rect width="960" height="554" fill="white" />
      <g v-for="(plane, k) in surfaces" :key="k" :opacity="plane.opacity">
        <polygon
          :points="plane.poly"
          :fill="['#fbfcfd', '#f8fafc', '#f4f7fa'][k]"
          stroke="#a2acb4"
          stroke-width="1.2"
        />
        <polyline v-for="g in plane.grid" :points="g" fill="none" stroke="#d7dfe5" stroke-width="1" />
      </g>
      <g v-for="ax in axes" :key="ax.i">
        <polyline :points="ax.edge" fill="none" stroke="#252d34" stroke-width="1.45" />
        <g v-for="tick in ax.ticks" :key="tick.x">
          <polyline :points="tick.line" stroke="#252d34" />
          <text :x="tick.label[0]" :y="tick.label[1] + 5" text-anchor="middle">{{ tick.x }}</text>
        </g>
        <text :transform="ax.tr" text-anchor="middle" y="6" font-size="18">{{ ax.name }}</text>
      </g>
      <g v-if="head" fill="none" stroke="#788997" stroke-width="1.1" stroke-dasharray="3 5">
        <polyline v-for="path in basisLines" :points="path" />
      </g>
      <polyline
        v-for="r in paths"
        :key="r.name"
        :points="r.pts"
        :stroke="r.color"
        :stroke-width="r.width || 2.8"
        :stroke-dasharray="r.dash || 'none'"
        stroke-linejoin="round"
        stroke-linecap="round"
        fill="none"
      />
      <g v-if="point">
        <polyline v-if="arrow" :points="arrow" fill="none" stroke="#242e41" stroke-width="2.5" />
        <circle :cx="point[0]" :cy="point[1]" r="5.5" fill="#162f48" stroke="white" stroke-width="1.8" />
      </g>
      <g
        v-for="(r, i) in paths"
        :key="'key' + i"
        :transform="'translate(' + (480 - 95 * paths.length + i * 190) + ' 532)'"
      >
        <path d="M0 0h39" :stroke="r.color" :stroke-width="3.2" :stroke-dasharray="r.dash || 'none'" />
        <text x="49" y="6">{{ r.name }}</text>
      </g>
    </svg>
  </div>
</template>
<style scoped>
.space-figure svg {
  touch-action: none;
  cursor: grab;
  user-select: none;
}
.space-figure svg:active {
  cursor: grabbing;
}
</style>
