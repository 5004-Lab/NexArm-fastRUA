<script setup>
import { ref, computed, onUnmounted, watch } from 'vue'
import { fmt } from './research.js'

const props = defineProps({
  code: String,
  observed: Array,    // 32 points [x, y]
  target: Array,      // 32 points [x, y]
  pred: Array,        // 32 points [x, y] (Fast-RUA + KG)
  control: Array,     // 32 points [x, y] (No-Graph)
  transformer: Array, // 32 points [x, y] (Transformer)
  times: Array,       // 64 timestamps
})

// UR5 standard link lengths in meters
const D1 = 0.089159
const A2 = 0.425
const A3 = 0.39225
const D4 = 0.10915
const D5 = 0.09465
const TOOL_LEN = 0.145 // Manipulation torch tool length

const az = ref(42)
const el = ref(28)
const step = ref(32)
const playing = ref(false)
const speed = ref(1)
const activeMethod = ref('pred')
let timer = null

function togglePlay() {
  if (playing.value) {
    playing.value = false
    clearInterval(timer)
    timer = null
    return
  }
  if (step.value >= 63) step.value = 0
  playing.value = true
  timer = setInterval(() => {
    if (step.value >= 63) {
      playing.value = false
      clearInterval(timer)
      timer = null
    } else {
      step.value += 1
    }
  }, Math.round(80 / speed.value))
}

watch(speed, () => {
  if (playing.value) {
    togglePlay()
    togglePlay()
  }
})

watch(() => props.code, () => {
  if (playing.value) togglePlay()
  step.value = 32
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
})

// Map normalized [0,1]x[0,1] image coords to physical UR5 workspace (meters)
function toWorld(pt) {
  const x = (pt[0] - 0.5) * 0.44 // [-0.22, +0.22] m
  const y = 0.34 + (1 - pt[1]) * 0.28 // [0.34, 0.62] m in front of UR5 base
  const z = 0.11 // Workpiece surface height (m)
  return [x, y, z]
}

// Analytical 6-DOF UR5-like IK for vertical-downward tool orientation
function solveUR5IK(tcp) {
  const [tx, ty, tz] = tcp
  const wx = tx
  const wy = ty
  const wz = tz + TOOL_LEN + D5 // Wrist center above TCP

  const r = Math.hypot(wx, wy)
  const q1 = Math.atan2(wy, wx) - Math.asin(Math.min(0.95, D4 / Math.max(r, D4 + 0.01)))
  const planarR = Math.sqrt(Math.max(0.001, r * r - D4 * D4))
  const dz = wz - D1
  const dist = Math.min(A2 + A3 - 0.02, Math.hypot(planarR, dz))

  const cosQ3 = Math.max(-0.99, Math.min(0.99, (dist * dist - A2 * A2 - A3 * A3) / (2 * A2 * A3)))
  const q3 = Math.acos(cosQ3) // elbow-up positive bend
  const alpha = Math.atan2(dz, planarR)
  const beta = Math.atan2(A3 * Math.sin(q3), A2 + A3 * Math.cos(q3))
  const q2 = -(alpha + beta) // negative shoulder pitch raises arm

  // Forward kinematics for link joint positions in 3D
  const c1 = Math.cos(q1), s1 = Math.sin(q1)
  const base = [0, 0, 0]
  const shoulder = [0, 0, D1]
  // Shoulder offset along wrist normal
  const nx = -s1 * D4, ny = c1 * D4
  const elbow = [
    c1 * A2 * Math.cos(-q2) + nx * 0.4,
    s1 * A2 * Math.cos(-q2) + ny * 0.4,
    D1 + A2 * Math.sin(-q2),
  ]
  const wrist1 = [
    wx - s1 * 0.02,
    wy + c1 * 0.02,
    wz,
  ]
  const flange = [tx, ty, tz + TOOL_LEN]
  const tip = [tx, ty, tz]
  const q4 = -(q2 + q3) - Math.PI / 2
  const q5 = Math.PI / 2
  const q6 = q1

  return {
    joints: [q1, q2, q3, q4, q5, q6].map((v) => (v * 180) / Math.PI),
    links: [base, shoulder, elbow, wrist1, flange, tip],
    reach: Math.hypot(wx, wy, wz - D1),
  }
}

const pathsWorld = computed(() => {
  const obs = (props.observed || []).map(toWorld)
  const build = (tail) => (tail?.length ? [...obs, ...tail.map(toWorld)] : [])
  return {
    obs,
    target: build(props.target),
    pred: build(props.pred),
    control: build(props.control),
    transformer: build(props.transformer),
  }
})

const currentPath = computed(() => {
  const p = pathsWorld.value[activeMethod.value]
  return p?.length ? p : pathsWorld.value.pred
})

const currentTCP = computed(() => currentPath.value[Math.min(step.value, currentPath.value.length - 1)] || [0, 0.45, 0.11])
const ik = computed(() => solveUR5IK(currentTCP.value))

// Physical kinematics & constraint telemetry
const telemetry = computed(() => {
  const path = currentPath.value
  const k = Math.min(step.value, path.length - 1)
  const t = props.times || []
  const dt = k > 0 && t[k] > t[k - 1] ? t[k] - t[k - 1] : 0.04
  let speedMs = 0
  let maxJointVel = 0
  if (k > 0 && path[k] && path[k - 1]) {
    speedMs = Math.hypot(path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1], path[k][2] - path[k - 1][2]) / dt
    const prevIk = solveUR5IK(path[k - 1])
    maxJointVel = Math.max(...ik.value.joints.map((q, i) => Math.abs(q - prevIk.joints[i]) / dt))
  }
  const reachMm = ik.value.reach * 1000
  return {
    tcpMm: currentTCP.value.map((v) => v * 1000),
    speedMmS: speedMs * 1000,
    maxJointVel,
    reachMm,
    inWorkspace: reachMm <= 850,
    withinSpeed: maxJointVel <= 180,
  }
})

// 3D -> 2D perspective projection
function project(pt) {
  const cx = 0.0, cy = 0.34, cz = 0.25
  const rx = pt[0] - cx, ry = pt[1] - cy, rz = pt[2] - cz
  const ra = (az.value * Math.PI) / 180
  const re = (el.value * Math.PI) / 180
  const x1 = rx * Math.cos(ra) - ry * Math.sin(ra)
  const y1 = rx * Math.sin(ra) + ry * Math.cos(ra)
  const z2 = rz * Math.cos(re) + y1 * Math.sin(re)
  const scale = 390
  return [340 + x1 * scale, 225 - z2 * scale]
}

const tablePoly = computed(() => {
  const pts = [
    [-0.28, 0.30, 0.105],
    [0.28, 0.30, 0.105],
    [0.28, 0.66, 0.105],
    [-0.28, 0.66, 0.105],
  ].map(project)
  return pts.map((p) => p.join(',')).join(' ')
})

const armProjected = computed(() => ik.value.links.map(project))

function polyPath(pts) {
  if (!pts?.length) return ''
  const proj = pts.map(project)
  return 'M' + proj.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L')
}

const tracksSVG = computed(() => [
  { key: 'target', name: '真实参考轨迹', color: '#1e293b', dash: '', width: 2.2, d: polyPath(pathsWorld.value.target.slice(31)) },
  { key: 'pred', name: '经验图谱 + Fast-RUA', color: '#0072bd', dash: '', width: 2.6, d: polyPath(pathsWorld.value.pred.slice(31)) },
  { key: 'control', name: '无图独立对照', color: '#d95319', dash: '5 3', width: 1.9, d: polyPath(pathsWorld.value.control.slice(31)) },
  { key: 'transformer', name: 'Transformer 基线', color: '#7e2f8e', dash: '2 2', width: 1.8, d: polyPath(pathsWorld.value.transformer.slice(31)) },
  { key: 'obs', name: '历史观测前缀', color: '#64748b', dash: '4 3', width: 1.8, d: polyPath(pathsWorld.value.obs) },
].filter((t) => t.d))
</script>

<template>
  <div class="dt-wrap">
    <div class="agent-row" style="margin-bottom: 8px">
      <button class="primary" @click="togglePlay">{{ playing ? '暂停仿真' : '播放 UR5 轨迹仿真' }}</button>
      <button class="textbtn" @click="step = 0">起点</button>
      <button class="textbtn" @click="step = 32">预测切换点</button>
      <label style="font-size: 12.5px">
        执行策略
        <select v-model="activeMethod">
          <option value="pred">经验图谱 + Fast-RUA</option>
          <option value="target">真实参考轨迹</option>
          <option value="control">无图独立对照</option>
          <option v-if="pathsWorld.transformer.length" value="transformer">Transformer 基线</option>
        </select>
      </label>
      <label style="font-size: 12.5px">
        倍速
        <select v-model.number="speed">
          <option :value="0.5">0.5×</option>
          <option :value="1">1×</option>
          <option :value="2">2×</option>
        </select>
      </label>
      <label style="font-size: 12.5px">时间步 {{ step + 1 }}/64 <input v-model.number="step" type="range" min="0" max="63" /></label>
      <label style="font-size: 12.5px">视角 {{ az }}° <input v-model.number="az" type="range" min="-180" max="180" /></label>
      <label style="font-size: 12.5px">俯仰 {{ el }}° <input v-model.number="el" type="range" min="5" max="80" /></label>
    </div>

    <svg viewBox="0 0 680 390" style="width: 100%; max-width: 760px; background: #f8fafc; border: 1px solid #d5e0ea">
      <!-- Workpiece table -->
      <polygon :points="tablePoly" fill="#eef3f8" stroke="#94a3b8" stroke-width="1.3" />
      <!-- Reference trajectories on workpiece -->
      <path
        v-for="t in tracksSVG"
        :key="t.key"
        :d="t.d"
        fill="none"
        :stroke="t.color"
        :stroke-width="t.width"
        :stroke-dasharray="t.dash || null"
      />
      <!-- UR5 Robot Base Pedestal -->
      <circle :cx="armProjected[0][0]" :cy="armProjected[0][1]" r="12" fill="#334155" />
      <!-- UR5 Links (Base -> Shoulder -> Elbow -> Wrist -> Flange) -->
      <line
        v-for="i in 4"
        :key="'link-' + i"
        :x1="armProjected[i - 1][0]" :y1="armProjected[i - 1][1]"
        :x2="armProjected[i][0]" :y2="armProjected[i][1]"
        :stroke="i <= 2 ? '#1e3a5f' : '#475569'"
        :stroke-width="i <= 2 ? 9 : 6.5"
        stroke-linecap="round"
      />
      <!-- Torch / Manipulation Tool (Flange -> TCP Tip) -->
      <line
        :x1="armProjected[4][0]" :y1="armProjected[4][1]"
        :x2="armProjected[5][0]" :y2="armProjected[5][1]"
        stroke="#d95319"
        stroke-width="4"
        stroke-linecap="round"
      />
      <!-- Joint spheres -->
      <circle
        v-for="(p, i) in armProjected.slice(0, 5)"
        :key="'joint-' + i"
        :cx="p[0]" :cy="p[1]"
        :r="i < 3 ? 6 : 4.5"
        fill="#0072bd" stroke="#fff" stroke-width="1.5"
      />
      <!-- Active TCP Point -->
      <circle :cx="armProjected[5][0]" :cy="armProjected[5][1]" r="4.5" fill="#e11d48" stroke="#fff" stroke-width="1.2" />

      <!-- Legend -->
      <g transform="translate(14, 18)">
        <g v-for="(t, i) in tracksSVG" :key="t.key" :transform="`translate(0, ${i * 18})`">
          <line x1="0" y1="-4" x2="22" y2="-4" :stroke="t.color" :stroke-width="t.width" :stroke-dasharray="t.dash || null" />
          <text x="28" y="0" font-size="11.5" fill="#0f172a" font-family="Arial, sans-serif">{{ t.name }}</text>
        </g>
      </g>
      <text x="14" y="376" font-size="11" fill="#475569" font-family="Arial, sans-serif">
        UR5 6-DOF 运动学链 (L₂=425 mm, L₃=392 mm, 工具长度=145 mm) · 相位：{{ step < 32 ? '历史观测阶段' : '在线轨迹生成阶段' }}
      </text>
    </svg>

    <div class="study-scroll" style="margin-top: 8px">
      <table class="research-table">
        <thead>
          <tr>
            <th>TCP 位置 (X, Y, Z) / mm</th>
            <th>TCP 瞬时速率</th>
            <th>关节角 q₁–q₆ / deg</th>
            <th>最大关节角速度</th>
            <th>物理约束校核</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>({{ fmt(telemetry.tcpMm[0], 1) }}, {{ fmt(telemetry.tcpMm[1], 1) }}, {{ fmt(telemetry.tcpMm[2], 1) }})</td>
            <td>{{ fmt(telemetry.speedMmS, 1) }} mm/s</td>
            <td>{{ ik.joints.map((q) => fmt(q, 1)).join(', ') }}</td>
            <td>{{ fmt(telemetry.maxJointVel, 1) }} °/s</td>
            <td>
              工作空间 {{ fmt(telemetry.reachMm, 0) }}/850 mm ({{ telemetry.inWorkspace ? '满足' : '越界' }}) ·
              速度 ({{ telemetry.withinSpeed ? '满足 ≤180°/s' : '超限' }})
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
