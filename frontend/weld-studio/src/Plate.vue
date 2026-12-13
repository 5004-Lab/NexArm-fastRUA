<script setup>
import { computed, ref, useId, onMounted, onBeforeUnmount } from 'vue'
import { layout } from './paper.js'
const props = defineProps({
  panels: { type: Array, required: true },
  columns: { type: Number, default: 3 },
  label: String,
  legend: { type: Boolean, default: true },
  interactive: Boolean,
})
const emit = defineEmits(['seek'])
const tag = useId().replace(/[^\w-]/g, '')
const root = ref(),
  width = ref(1050)
let observer
onMounted(() => {
  observer = new ResizeObserver((e) => {
    const w = e[0].contentRect.width
    if (w) width.value = w
  })
  observer.observe(root.value)
})
onBeforeUnmount(() => observer?.disconnect())
const cols = computed(() =>
  Math.max(
    1,
    Math.min(props.columns, props.panels.length, width.value < 570 ? 1 : width.value < 835 ? 2 : 3),
  ),
)
const w = computed(() =>
  cols.value === 3 ? 350 : cols.value === 2 ? 478 : width.value < 570 ? 381 : 958,
)
const h = computed(() =>
  cols.value === 3 ? 273 : cols.value === 2 ? 307 : width.value < 570 ? 282 : 351,
)
const W = computed(() => w.value * cols.value)
const base = computed(() => Math.ceil(props.panels.length / cols.value) * h.value)
const panels = computed(() =>
  props.panels.map((p, i) => ({
    ...layout(p, w.value, h.value, w.value < 500),
    x0: (i % cols.value) * w.value,
    y0: Math.floor(i / cols.value) * h.value,
    idx: i,
  })),
)
const rows = computed(() => {
  if (!props.legend) return []
  const keys = new Map()
  for (const p of panels.value)
    for (const s of p.paths) if (s.name && !keys.has(s.name) && !s.hideLegend) keys.set(s.name, s)
  if (keys.size <= 1) return []
  const result = []
  let row = [],
    size = 0
  function flush() {
    if (!row.length) return
    const off = (W.value - size + 20) / 2
    result.push(row.map((s) => ({ ...s, offset: s.offset + off })))
    size = 0
    row = []
  }
  for (const s of keys.values()) {
    const a = 67 + Array.from(s.name).reduce((n, c) => n + (c.charCodeAt(0) > 255 ? 16 : 8.6), 0)
    if (size + a > W.value - 16) flush()
    row.push({ ...s, offset: size })
    size += a
  }
  flush()
  return result
})
const H = computed(() => base.value + rows.value.length * 25 + 8)
function seek(e, p) {
  if (!props.interactive) return
  const m = e.currentTarget.getScreenCTM()
  if (!m) return
  const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse())
  let min = Infinity,
    loc
  for (const [j, s] of p.lines.entries())
    s.data.forEach(([x, y], i) => {
      const dist = Math.hypot(pt.x - p.X(x), pt.y - p.Y(y))
      if (dist < min) {
        min = dist
        loc = { panel: p.idx, line: j, index: i, x, y }
      }
    })
  if (loc) emit('seek', loc)
}
</script>
<template>
  <div ref="root" class="paper-plate">
    <svg
      :viewBox="'0 0 ' + W + ' ' + H"
      role="img"
      :aria-label="label || panels.map((x) => x.title).join('、')"
      font-family="Helvetica,Arial,Microsoft YaHei,sans-serif"
      :font-size="w > 500 ? 17 : 16"
      fill="#10151a"
    >
      <rect width="100%" height="100%" fill="#fff" />
      <g
        v-for="p in panels"
        :key="p.idx"
        :transform="'translate(' + p.x0 + ' ' + p.y0 + ')'"
        @click="seek($event, p)"
        :style="{ cursor: interactive ? 'crosshair' : 'default' }"
      >
        <defs>
          <clipPath :id="tag + '-box-' + p.idx">
            <rect :x="p.left" :y="p.top" :width="p.right - p.left" :height="p.bottom - p.top" />
          </clipPath>
        </defs>
        <text v-if="p.title" :x="p.left" y="23" font-size="17" font-weight="700">
          ({{ String.fromCharCode(97 + p.idx) }}) {{ p.title }}
        </text>
        <text v-if="p.y.exp" :x="p.right - 2" y="23" text-anchor="end" font-size="14">
          ×10
          <tspan dy="-6" font-size="11">{{ p.y.exp }}</tspan>
        </text>
        <g v-for="t in p.y.ticks" :key="t.value" :transform="'translate(0 ' + p.Y(t.value) + ')'">
          <path :d="'M' + p.left + ' 0H' + p.right" stroke="#dbe3ea" stroke-width="0.9" />
          <path :d="'M' + p.left + ' 0h-6'" stroke="#111" stroke-width="1.3" />
          <text :x="p.left - 11" y="5" text-anchor="end">{{ t.label }}</text>
        </g>
        <g
          v-for="t in p.x.ticks"
          :key="t.value"
          :transform="'translate(' + p.X(t.value) + ' ' + p.bottom + ')'"
        >
          <path d="M0 0v6" stroke="#111" stroke-width="1.3" />
          <text y="24" text-anchor="middle">{{ t.label }}</text>
        </g>
        <path
          :d="'M' + p.left + ' ' + p.top + 'V' + p.bottom + 'H' + p.right"
          fill="none"
          stroke="#111"
          stroke-width="1.45"
        />
        <text :x="(p.left + p.right) / 2" :y="h - 8" text-anchor="middle">
          {{ p.xlabel }}
          <tspan v-if="p.x.exp">
            ×10
            <tspan dy="-5" font-size="11">{{ p.x.exp }}</tspan>
          </tspan>
        </text>
        <text
          :transform="'translate(20 ' + (p.top + p.bottom) / 2 + ') rotate(-90)'"
          text-anchor="middle"
        >
          {{ p.ylabel }}
        </text>
        <g :clip-path="'url(#' + tag + '-box-' + p.idx + ')'">
          <line
            v-for="v in p.marks"
            :key="v"
            :x1="p.X(v)"
            :x2="p.X(v)"
            :y1="p.top"
            :y2="p.bottom"
            stroke="#8493a1"
            stroke-width="1.3"
            stroke-dasharray="5 5"
          />
          <g v-for="(s, i) in p.paths" :key="i" :stroke="s.color" fill="none" stroke-linejoin="round">
            <path v-if="s.band" :d="s.band" stroke="none" :fill="s.color" fill-opacity="0.17" />
            <path
              v-if="!s.onlyDots"
              :d="s.path"
              :stroke-width="s.width"
              :stroke-dasharray="s.dash || 'none'"
            />
            <template v-if="s.onlyDots || s.dots || s.pts.length === 1">
              <circle
                v-for="([x, y], j) in s.pts"
                :key="j"
                :cx="x"
                :cy="y"
                :r="s.r || 3.3"
                stroke-width="1.9"
                :fill="s.solid ? s.color : '#fff'"
              />
            </template>
          </g>
          <g
            v-for="([x, lo, hi], j) in p.bars"
            :key="'bar' + j"
            stroke="#182a39"
            stroke-width="1.9"
            fill="none"
          >
            <path :d="'M' + (p.X(x) - 5) + ' ' + p.Y(lo) + 'h10m-5 0V' + p.Y(hi) + 'm-5 0h10'" />
          </g>
          <circle
            v-if="p.marker"
            :cx="p.X(p.marker[0])"
            :cy="p.Y(p.marker[1])"
            r="4.5"
            :fill="p.markerColor || '#182a39'"
          />
          <text
            v-if="p.empty"
            :x="(p.left + p.right) / 2"
            :y="(p.top + p.bottom) / 2"
            text-anchor="middle"
            fill="#425672"
          >
            {{ p.empty }}
          </text>
        </g>
      </g>
      <g
        v-for="(r, i) in rows"
        :key="i"
        :transform="'translate(0 ' + (base + 15 + i * 25) + ')'"
        font-size="15.5"
      >
        <g v-for="s in r" :key="s.name" :transform="'translate(' + s.offset + ' 0)'">
          <path
            v-if="!s.onlyDots"
            d="M0 0h32"
            :stroke="s.color"
            :stroke-width="s.width"
            :stroke-dasharray="s.dash || 'none'"
          />
          <circle
            v-if="s.onlyDots || s.dots"
            cx="16"
            cy="0"
            r="3.2"
            :stroke="s.color"
            stroke-width="1.9"
            :fill="s.solid ? s.color : '#fff'"
          />
          <text x="41" y="5">{{ s.name }}</text>
        </g>
      </g>
    </svg>
  </div>
</template>
<style scoped>
.paper-plate {
  background: white;
  width: 100%;
  margin: 6px auto;
}
svg {
  display: block;
  width: 100%;
  height: auto;
}
figure.wide .paper-plate svg,
figure:fullscreen .paper-plate svg {
  max-height: calc(100dvh - 128px);
}
</style>
