<script setup>
import { ref, computed } from 'vue'
import { fmt } from './research.js'

const props = defineProps({
  code: String,
  observed: Array,    // 32 points [x, y]
  target: Array,      // 32 points [x, y]
  pred: Array,        // 32 points [x, y]
  control: Array,     // 32 points [x, y]
  vlm: Array,         // 32 points [x, y] (Qwen3-VL zero-shot)
  flow: Array,        // 32 points [x, y] (Conditional Flow Matching)
  transformer: Array, // 32 points [x, y]
})

const az = ref(-38)
const el = ref(27)
const showShadow = ref(true)
const mode = ref('physical') // 'physical' (mm 3D space) or 'manifold' (normalized X, Y, tau)

function preset(a, e) {
  az.value = a
  el.value = e
}

// Convert normalized 2D + phase into physical seam-frame 3D coordinates (mm) or normalized manifold
function build3DPoints(pts, startStep) {
  if (!pts?.length) return []
  const obs = props.observed || pts
  const refTail = props.target || props.pred || pts
  const full = [...obs, ...refTail]
  const p0 = full[0]
  const dxNet = full[full.length - 1][0] - p0[0]
  const dyNet = full[full.length - 1][1] - p0[1]
  const norm = Math.hypot(dxNet, dyNet) || 1
  const ex = dxNet / norm, ey = dyNet / norm
  const nx = -ey, ny = ex

  return pts.map((p, idx) => {
    const g = startStep + idx
    const tau = (g - 31.5) / 32.0 // [-0.98, +1.0]
    if (mode.value === 'manifold') {
      return [p[0], p[1], tau]
    }
    // Physical workpiece coordinates in mm: S (progression), D (lateral weave), Z (tool standoff modulation)
    const rx = p[0] - p0[0], ry = p[1] - p0[1]
    const sMm = (rx * ex + ry * ey) * 180.0
    const dMm = (rx * nx + ry * ny) * 140.0
    const zMm = 12.0 + 2.4 * Math.cos(Math.min(Math.abs(dMm) / 10.0, 1.0) * Math.PI) + g * 0.04
    return [sMm, dMm, zMm]
  })
}

const seriesList = computed(() => {
  const list = []
  if (props.observed?.length) {
    list.push({
      key: 'obs',
      name: '历史观测前缀',
      color: '#4d5b6a',
      dash: '4 2.5',
      width: 1.7,
      pts: build3DPoints(props.observed, 0),
    })
  }
  if (props.target?.length) {
    list.push({
      key: 'target',
      name: '真实参考轨迹',
      color: '#111111',
      dash: '',
      width: 2.3,
      pts: build3DPoints(props.target, 32),
    })
  }
  if (props.pred?.length) {
    list.push({
      key: 'pred',
      name: '经验先验快慢协同（本文）',
      color: '#0072BD',
      dash: '',
      width: 2.5,
      pts: build3DPoints(props.pred, 32),
    })
  }
  if (props.control?.length) {
    list.push({
      key: 'control',
      name: '无经验图谱消融',
      color: '#D95319',
      dash: '5 3',
      width: 1.8,
      pts: build3DPoints(props.control, 32),
    })
  }
  if (props.flow?.length) {
    list.push({
      key: 'flow',
      name: '条件流匹配生成 (CFM)',
      color: '#77AC30',
      dash: '6 2 1.5 2',
      width: 1.8,
      pts: build3DPoints(props.flow, 32),
    })
  }
  if (props.vlm?.length) {
    list.push({
      key: 'vlm',
      name: '多模态大模型零样本',
      color: '#7E2F8E',
      dash: '2.2 2.2',
      width: 1.8,
      pts: build3DPoints(props.vlm, 32),
    })
  }
  if (props.transformer?.length) {
    list.push({
      key: 'tr',
      name: 'Transformer 序列基线',
      color: '#EDB120',
      dash: '4 2',
      width: 1.7,
      pts: build3DPoints(props.transformer, 32),
    })
  }
  return list
})

function niceBounds(vals) {
  let lo = Math.min(...vals), hi = Math.max(...vals)
  const span = Math.max(hi - lo, 1e-3)
  lo -= span * 0.08
  hi += span * 0.08
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => lo + t * (hi - lo))
  return { lo, hi, ticks }
}

const axes = computed(() => {
  const all = seriesList.value.flatMap((s) => s.pts)
  if (!all.length) {
    return {
      x: { lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1] },
      y: { lo: 0, hi: 1, ticks: [0, 0.25, 0.5, 0.75, 1] },
      z: { lo: -1, hi: 1, ticks: [-1, -0.5, 0, 0.5, 1] },
    }
  }
  return {
    x: niceBounds(all.map((p) => p[0])),
    y: niceBounds(all.map((p) => p[1])),
    z: niceBounds(all.map((p) => p[2])),
  }
})

// MATLAB-style orthographic-perspective 3D projection into [-1, 1]^3 cube
function project(pt) {
  const ax = axes.value
  const nx = ((pt[0] - ax.x.lo) / (ax.x.hi - ax.x.lo) - 0.5) * 2
  const ny = ((pt[1] - ax.y.lo) / (ax.y.hi - ax.y.lo) - 0.5) * 2
  const nz = ((pt[2] - ax.z.lo) / (ax.z.hi - ax.z.lo) - 0.5) * 2
  const ra = (az.value * Math.PI) / 180
  const re = (el.value * Math.PI) / 180
  const ca = Math.cos(ra), sa = Math.sin(ra)
  const ce = Math.cos(re), se = Math.sin(re)
  const u = nx * ca - ny * sa
  const depth = nx * sa + ny * ca
  const v = nz * ce - depth * se
  return [355 + u * 155, 212 - v * 126, depth]
}

// Back wall selection like MATLAB plot3 box
const backWalls = computed(() => {
  const ax = axes.value
  const ra = (az.value * Math.PI) / 180
  const backX = Math.sin(ra) >= 0 ? ax.x.hi : ax.x.lo
  const backY = Math.cos(ra) >= 0 ? ax.y.hi : ax.y.lo
  const frontX = backX === ax.x.hi ? ax.x.lo : ax.x.hi
  const frontY = backY === ax.y.hi ? ax.y.lo : ax.y.hi
  const z0 = ax.z.lo, z1 = ax.z.hi

  const poly = (pts) => pts.map(project).map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ')
  const seg = (a, b) => {
    const pa = project(a), pb = project(b)
    return { x1: pa[0], y1: pa[1], x2: pb[0], y2: pb[1] }
  }

  const gridLines = []
  // Floor XY grid
  for (const tx of ax.x.ticks) gridLines.push(seg([tx, ax.y.lo, z0], [tx, ax.y.hi, z0]))
  for (const ty of ax.y.ticks) gridLines.push(seg([ax.x.lo, ty, z0], [ax.x.hi, ty, z0]))
  // Back XZ wall grid
  for (const tx of ax.x.ticks) gridLines.push(seg([tx, backY, z0], [tx, backY, z1]))
  for (const tz of ax.z.ticks) gridLines.push(seg([ax.x.lo, backY, tz], [ax.x.hi, backY, tz]))
  // Back YZ wall grid
  for (const ty of ax.y.ticks) gridLines.push(seg([backX, ty, z0], [backX, ty, z1]))
  for (const tz of ax.z.ticks) gridLines.push(seg([backX, ax.y.lo, tz], [backX, ax.y.hi, tz]))

  // Outer MATLAB axis spines + tick marks
  const ticks = []
  const digits = mode.value === 'physical' ? 1 : 2
  for (const tx of ax.x.ticks) {
    const p = project([tx, frontY, z0])
    const pOut = project([tx, frontY + (frontY - backY) * 0.04, z0])
    ticks.push({ x1: p[0], y1: p[1], x2: pOut[0], y2: pOut[1], lx: pOut[0], ly: pOut[1] + 11, text: fmt(tx, digits), anchor: 'middle' })
  }
  for (const ty of ax.y.ticks) {
    const p = project([frontX, ty, z0])
    const pOut = project([frontX + (frontX - backX) * 0.04, ty, z0])
    ticks.push({ x1: p[0], y1: p[1], x2: pOut[0], y2: pOut[1], lx: pOut[0] + (pOut[0] >= p[0] ? 4 : -4), ly: pOut[1] + 10, text: fmt(ty, digits), anchor: pOut[0] >= p[0] ? 'start' : 'end' })
  }
  for (const tz of ax.z.ticks) {
    const p = project([frontX, backY, tz])
    const pOut = project([frontX + (frontX - backX) * 0.04, backY, tz])
    ticks.push({ x1: p[0], y1: p[1], x2: pOut[0], y2: pOut[1], lx: pOut[0] - 5, ly: pOut[1] + 3, text: fmt(tz, digits), anchor: 'end' })
  }

  const spines = [
    seg([ax.x.lo, frontY, z0], [ax.x.hi, frontY, z0]),
    seg([frontX, ax.y.lo, z0], [frontX, ax.y.hi, z0]),
    seg([frontX, backY, z0], [frontX, backY, z1]),
  ]

  const xMid = project([(ax.x.lo + ax.x.hi) / 2, frontY + (frontY - backY) * 0.17, z0])
  const yMid = project([frontX + (frontX - backX) * 0.18, (ax.y.lo + ax.y.hi) / 2, z0])
  const zMid = project([frontX + (frontX - backX) * 0.16, backY, (z0 + z1) / 2])

  return {
    floor: poly([[ax.x.lo, ax.y.lo, z0], [ax.x.hi, ax.y.lo, z0], [ax.x.hi, ax.y.hi, z0], [ax.x.lo, ax.y.hi, z0]]),
    wallXZ: poly([[ax.x.lo, backY, z0], [ax.x.hi, backY, z0], [ax.x.hi, backY, z1], [ax.x.lo, backY, z1]]),
    wallYZ: poly([[backX, ax.y.lo, z0], [backX, ax.y.hi, z0], [backX, ax.y.hi, z1], [backX, ax.y.lo, z1]]),
    gridLines,
    spines,
    ticks,
    titles: [
      { x: xMid[0], y: xMid[1] + 14, text: mode.value === 'physical' ? '主推进轴 s / mm' : '归一化横轴 X / W' },
      { x: yMid[0], y: yMid[1] + 14, text: mode.value === 'physical' ? '横向摆幅轴 d / mm' : '归一化纵轴 Y / H' },
      { x: zMid[0] - 18, y: zMid[1], text: mode.value === 'physical' ? '工具高度 z / mm' : '连续相位 τ' },
    ],
    zFloor: z0,
  }
})

const renderedSeries = computed(() => {
  const z0 = backWalls.value.zFloor
  return seriesList.value.map((s) => {
    const pts = s.pts.map(project)
    const floorPts = s.pts.map((p) => project([p[0], p[1], z0]))
    return {
      ...s,
      d: 'M' + pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L'),
      shadowD: 'M' + floorPts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L'),
      start: pts[0],
      end: pts[pts.length - 1],
    }
  })
})
</script>

<template>
  <div class="matlab3d-wrap">
    <div class="agent-row" style="margin-bottom: 6px">
      <label style="font-size: 12.5px">
        坐标系
        <select v-model="mode">
          <option value="physical">三维物理工作空间 (s, d, z / mm)</option>
          <option value="manifold">归一化时空相位流形 (X, Y, τ)</option>
        </select>
      </label>
      <button class="textbtn" @click="preset(-38, 27)">MATLAB 默认三维视角</button>
      <button class="textbtn" @click="preset(0, 88)">X-Y 俯视图</button>
      <button class="textbtn" @click="preset(-90, 8)">摆幅-高度剖面</button>
      <label style="font-size: 12px"><input type="checkbox" v-model="showShadow" /> 底面正交投影</label>
      <label style="font-size: 12px">Az {{ az }}° <input v-model.number="az" type="range" min="-175" max="175" /></label>
      <label style="font-size: 12px">El {{ el }}° <input v-model.number="el" type="range" min="4" max="88" /></label>
    </div>

    <svg
      viewBox="0 0 740 415"
      xmlns="http://www.w3.org/2000/svg"
      style="width: 100%; max-width: 780px; background: #ffffff; border: 1px solid #c9d3dd"
    >
      <rect width="740" height="415" fill="#ffffff" />
      <!-- MATLAB 3D Coordinate Box Back Planes -->
      <polygon :points="backWalls.wallXZ" fill="#f9fbfd" stroke="#c8d0d8" stroke-width="0.8" />
      <polygon :points="backWalls.wallYZ" fill="#f5f8fb" stroke="#c8d0d8" stroke-width="0.8" />
      <polygon :points="backWalls.floor" fill="#fcfdfe" stroke="#c8d0d8" stroke-width="0.8" />

      <!-- Dotted MATLAB Grid Lines -->
      <line
        v-for="(g, i) in backWalls.gridLines"
        :key="'g-' + i"
        :x1="g.x1" :y1="g.y1" :x2="g.x2" :y2="g.y2"
        stroke="#d5dde5" stroke-width="0.75" stroke-dasharray="2.2 2.2"
      />

      <!-- Bottom Plane Orthogonal Shadow Projections -->
      <template v-if="showShadow">
        <path
          v-for="s in renderedSeries"
          :key="s.key + '-sh'"
          :d="s.shadowD"
          fill="none"
          :stroke="s.color"
          stroke-opacity="0.22"
          stroke-width="1.3"
          :stroke-dasharray="s.dash || null"
        />
      </template>

      <!-- Main 3D Trajectories -->
      <path
        v-for="s in renderedSeries"
        :key="s.key"
        :d="s.d"
        fill="none"
        :stroke="s.color"
        :stroke-width="s.width"
        :stroke-dasharray="s.dash || null"
        stroke-linejoin="round"
        stroke-linecap="round"
      />
      <!-- Terminal & Transition Markers -->
      <circle
        v-for="s in renderedSeries"
        :key="s.key + '-pt'"
        :cx="s.end[0]" :cy="s.end[1]"
        :r="s.key === 'pred' || s.key === 'target' ? 3.5 : 2.6"
        :fill="s.color"
        stroke="#ffffff"
        stroke-width="0.9"
      />

      <!-- Crisp Black Outer Axis Spines -->
      <line
        v-for="(sp, i) in backWalls.spines"
        :key="'sp-' + i"
        :x1="sp.x1" :y1="sp.y1" :x2="sp.x2" :y2="sp.y2"
        stroke="#1a1a1a" stroke-width="1.15"
      />
      <!-- Outward Tick Marks & Tick Labels -->
      <g v-for="(tk, i) in backWalls.ticks" :key="'tk-' + i">
        <line :x1="tk.x1" :y1="tk.y1" :x2="tk.x2" :y2="tk.y2" stroke="#1a1a1a" stroke-width="0.95" />
        <text
          :x="tk.lx" :y="tk.ly"
          :text-anchor="tk.anchor"
          font-size="10.5"
          font-family="'Times New Roman', Arial, serif"
          fill="#1a1a1a"
        >{{ tk.text }}</text>
      </g>

      <!-- Axis Titles -->
      <text
        v-for="(tl, i) in backWalls.titles"
        :key="'tl-' + i"
        :x="tl.x" :y="tl.y"
        text-anchor="middle"
        font-size="11.5"
        font-weight="600"
        font-family="Arial, 'Microsoft YaHei', sans-serif"
        fill="#111827"
      >{{ tl.text }}</text>

      <!-- MATLAB Boxed Legend -->
      <g transform="translate(515, 16)">
        <rect
          x="0" y="0" width="210" :height="renderedSeries.length * 17 + 12"
          fill="#ffffff" fill-opacity="0.94" stroke="#262626" stroke-width="0.85"
        />
        <g v-for="(s, idx) in renderedSeries" :key="s.key + '-lg'" :transform="`translate(9, ${15 + idx * 17})`">
          <line x1="0" y1="-3.5" x2="22" y2="-3.5" :stroke="s.color" :stroke-width="s.width" :stroke-dasharray="s.dash || null" />
          <circle cx="11" cy="-3.5" r="2.3" :fill="s.color" />
          <text x="28" y="0" font-size="10.8" fill="#111111" font-family="Arial, 'Microsoft YaHei', sans-serif">{{ s.name }}</text>
        </g>
      </g>
    </svg>
  </div>
</template>
