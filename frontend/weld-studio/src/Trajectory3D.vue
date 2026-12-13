<script setup>
import { ref, computed } from 'vue'
import { fmt } from './research.js'

const props = defineProps({
  code: String,
  observed: Array, // [[x, y], ...] length 32
  target: Array,   // [[x, y], ...] length 32
  pred: Array,     // [[x, y], ...] length 32 (Graph + Fast-RUA)
  control: Array,  // [[x, y], ...] optional (No-Graph)
  transformer: Array, // optional comparative baseline
})

const az = ref(38) // azimuth degrees
const el = ref(26) // elevation degrees

function preset(a, e) {
  az.value = a
  el.value = e
}

const seriesList = computed(() => {
  const list = []
  if (props.observed?.length) {
    list.push({
      name: '历史观测 (t ∈ [-1, 0])',
      color: '#5c6b7a',
      dash: '4 3',
      pts: props.observed.map((p, i) => [p[0], p[1], (i - 31) / 32]),
    })
  }
  if (props.target?.length) {
    list.push({
      name: '真实后段轨迹',
      color: '#1f2937',
      dash: '',
      pts: props.target.map((p, i) => [p[0], p[1], (i + 1) / 32]),
    })
  }
  if (props.pred?.length) {
    list.push({
      name: '经验图谱 + Fast-RUA',
      color: '#0072bd',
      dash: '',
      pts: props.pred.map((p, i) => [p[0], p[1], (i + 1) / 32]),
    })
  }
  if (props.control?.length) {
    list.push({
      name: '无图独立对照',
      color: '#d95319',
      dash: '5 3',
      pts: props.control.map((p, i) => [p[0], p[1], (i + 1) / 32]),
    })
  }
  if (props.transformer?.length) {
    list.push({
      name: 'Transformer 基线',
      color: '#7e2f8e',
      dash: '2 2',
      pts: props.transformer.map((p, i) => [p[0], p[1], (i + 1) / 32]),
    })
  }
  return list
})

const bounds = computed(() => {
  const all = seriesList.value.flatMap((s) => s.pts)
  if (!all.length) return { x0: 0, x1: 1, y0: 0, y1: 1, z0: -1, z1: 1 }
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity
  for (const [x, y] of all) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x)
    y0 = Math.min(y0, y); y1 = Math.max(y1, y)
  }
  const dx = Math.max(x1 - x0, 0.04) * 0.12
  const dy = Math.max(y1 - y0, 0.04) * 0.12
  return { x0: x0 - dx, x1: x1 + dx, y0: y0 - dy, y1: y1 + dy, z0: -1, z1: 1 }
})

function project(pt) {
  const b = bounds.value
  const nx = ((pt[0] - b.x0) / (b.x1 - b.x0) - 0.5) * 1.6
  const ny = ((pt[1] - b.y0) / (b.y1 - b.y0) - 0.5) * 1.6
  const nz = ((pt[2] - b.z0) / (b.z1 - b.z0) - 0.5) * 1.4
  const radA = (az.value * Math.PI) / 180
  const radE = (el.value * Math.PI) / 180
  const ca = Math.cos(radA), sa = Math.sin(radA)
  const ce = Math.cos(radE), se = Math.sin(radE)
  const x1 = nx * ca - ny * sa
  const y1 = nx * sa + ny * ca
  const y2 = y1 * ce - nz * se
  const scale = 210
  return [310 + x1 * scale, 195 - (nz * ce + y1 * se) * scale * 0.85, y2]
}

const boxLines = computed(() => {
  const b = bounds.value
  const corners = [
    [b.x0, b.y0, b.z0], [b.x1, b.y0, b.z0], [b.x1, b.y1, b.z0], [b.x0, b.y1, b.z0],
    [b.x0, b.y0, b.z1], [b.x1, b.y0, b.z1], [b.x1, b.y1, b.z1], [b.x0, b.y1, b.z1],
  ].map(project)
  const pairs = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ]
  return pairs.map(([i, j]) => ({
    x1: corners[i][0], y1: corners[i][1],
    x2: corners[j][0], y2: corners[j][1],
  }))
})

const axisLabels = computed(() => {
  const b = bounds.value
  const px = project([b.x1, b.y0, b.z0])
  const py = project([b.x0, b.y1, b.z0])
  const pz = project([b.x0, b.y0, b.z1])
  return [
    { x: px[0], y: px[1] + 14, text: `X [${fmt(b.x0, 2)}, ${fmt(b.x1, 2)}]` },
    { x: py[0], y: py[1] + 14, text: `Y [${fmt(b.y0, 2)}, ${fmt(b.y1, 2)}]` },
    { x: pz[0] - 8, y: pz[1] - 8, text: '归一化相位 τ ∈ [-1, 1]' },
  ]
})

const projectedSeries = computed(() =>
  seriesList.value.map((s) => {
    const pts = s.pts.map(project)
    return {
      ...s,
      d: 'M' + pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L'),
      end: pts[pts.length - 1],
    }
  }),
)
</script>

<template>
  <div class="traj3d-wrap">
    <div class="agent-row" style="margin-bottom: 6px">
      <button class="textbtn" @click="preset(38, 26)">等轴测 3D</button>
      <button class="textbtn" @click="preset(0, 90)">X-Y 平面</button>
      <button class="textbtn" @click="preset(0, 0)">X-τ 侧视</button>
      <button class="textbtn" @click="preset(90, 0)">Y-τ 侧视</button>
      <label style="font-size: 12px">方位角 {{ az }}° <input v-model.number="az" type="range" min="-180" max="180" /></label>
      <label style="font-size: 12px">俯仰角 {{ el }}° <input v-model.number="el" type="range" min="-90" max="90" /></label>
    </div>
    <svg viewBox="0 0 620 360" style="width: 100%; max-width: 680px; background: #fff; border: 1px solid #d5e0ea">
      <line
        v-for="(l, i) in boxLines"
        :key="i"
        :x1="l.x1" :y1="l.y1" :x2="l.x2" :y2="l.y2"
        stroke="#d6e0ea" stroke-width="1" stroke-dasharray="3 3"
      />
      <path
        v-for="s in projectedSeries"
        :key="s.name"
        :d="s.d"
        fill="none"
        :stroke="s.color"
        stroke-width="2.1"
        :stroke-dasharray="s.dash || null"
      />
      <circle
        v-for="s in projectedSeries"
        :key="s.name + '-end'"
        :cx="s.end[0]" :cy="s.end[1]" r="3.6"
        :fill="s.color"
      />
      <text
        v-for="lb in axisLabels"
        :key="lb.text"
        :x="lb.x" :y="lb.y"
        font-size="11" fill="#3a5266" font-family="Arial, sans-serif"
      >{{ lb.text }}</text>
      <g transform="translate(14, 18)">
        <g v-for="(s, idx) in projectedSeries" :key="s.name" :transform="`translate(0, ${idx * 18})`">
          <line x1="0" y1="-4" x2="20" y2="-4" :stroke="s.color" stroke-width="2.2" :stroke-dasharray="s.dash || null" />
          <text x="26" y="0" font-size="11.5" fill="#142d40" font-family="Arial, sans-serif">{{ s.name }}</text>
        </g>
      </g>
    </svg>
  </div>
</template>
