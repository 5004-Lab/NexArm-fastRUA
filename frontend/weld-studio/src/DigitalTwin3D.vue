<script setup>
import { ref, shallowRef, computed, watch, onMounted, onUnmounted } from 'vue'
import { request, studio, url, fmt } from './research.js'

const props = defineProps({
  code: String,
  observed: Array,    // 32 points [x, y]
  target: Array,      // 32 points [x, y]
  pred: Array,        // 32 points [x, y]
  control: Array,     // 32 points [x, y]
  vlm: Array,         // 32 points [x, y]
  flow: Array,        // 32 points [x, y]
  transformer: Array, // 32 points [x, y]
})

const seam = ref('groove_full')
const activeMethod = ref('pred')
const state = shallowRef(null)
const liveFrameSrc = ref('')
const rolloutCache = shallowRef(null) // { method, frames: string[], steps: object[] }
const buffering = ref(false)
const busy = ref(false)
const playing = ref(false)
const step = ref(16)
const err = ref('')
let rafId = null
let lastTickMs = 0
let dragging = false
let lastX = 0
let lastY = 0
let pendingDx = 0
let pendingDy = 0
let camInFlight = false

const methodLabels = {
  pred: '经验先验快慢协同策略（本文）',
  target: '真实参考轨迹 (Ground Truth)',
  control: '消融 · 无经验图谱独立模型',
  flow: '生成模型 · 条件流匹配 (CFM)',
  vlm: '大模型 · Qwen3-VL 零样本预测',
  transformer: '序列模型 · Transformer 轨迹生成',
}

const frameSrc = computed(() => liveFrameSrc.value || url('mujoco-frame', { q: 78 }))
let warmPromise = null
let warmMethod = ''

function applyFrame(res) {
  if (res?.frame_b64) {
    liveFrameSrc.value = 'data:image/jpeg;base64,' + res.frame_b64
  }
}

async function warmRollout(method = activeMethod.value) {
  if (!studio.overview?.key) return null
  if (warmPromise && warmMethod === method) return warmPromise
  buffering.value = true
  warmMethod = method
  warmPromise = (async () => {
    try {
      const bundle = await request('mujoco', {}, { action: 'rollout', method, quality: 62 })
      if (bundle?.frames?.length && method === activeMethod.value) {
        rolloutCache.value = { method, frames: bundle.frames, steps: bundle.steps || [] }
      }
      return rolloutCache.value
    } catch {
      return null
    } finally {
      buffering.value = false
      warmPromise = null
      warmMethod = ''
    }
  })()
  return warmPromise
}

async function syncSimulation(execute = false) {
  if (!props.observed?.length || !props.pred?.length || !studio.overview?.key) return
  busy.value = true
  err.value = ''
  rolloutCache.value = null
  try {
    const tracks = {
      target: props.target,
      pred: props.pred,
      control: props.control,
      vlm: props.vlm,
      flow: props.flow,
      transformer: props.transformer,
    }
    const res = await request('mujoco', {}, {
      action: 'simulate',
      code: props.code,
      seam: seam.value,
      method: activeMethod.value,
      observed: props.observed,
      tracks,
      step: step.value,
      execute,
      with_frame: true,
      quality: 78,
    })
    state.value = res
    step.value = res.step ?? step.value
    applyFrame(res)
    // Pre-cache all 48 frames in background for zero-lag real-time playback
    warmRollout(activeMethod.value)
  } catch (e) {
    err.value = e.message
  } finally {
    busy.value = false
  }
}

function applyCachedStep(idx) {
  const c = rolloutCache.value
  if (!c || c.method !== activeMethod.value || !c.frames[idx]) return false
  step.value = idx
  liveFrameSrc.value = 'data:image/jpeg;base64,' + c.frames[idx]
  const st = c.steps?.[idx]
  if (st && state.value) {
    state.value = { ...state.value, ...st }
  }
  return true
}

async function seekStep(idx, execute = false) {
  if (applyCachedStep(idx)) return
  step.value = idx
  if (!studio.overview?.key) return
  try {
    const res = await request('mujoco', {}, {
      action: 'seek',
      step: idx,
      method: activeMethod.value,
      execute,
      with_frame: true,
      quality: 76,
    })
    state.value = res
    applyFrame(res)
  } catch (e) {
    err.value = e.message
  }
}

async function cameraPreset(preset) {
  if (!studio.overview?.key) return
  rolloutCache.value = null
  try {
    const res = await request('mujoco', {}, { action: 'camera', preset, with_frame: true, quality: 80 })
    applyFrame(res)
    warmRollout(activeMethod.value)
  } catch (e) {
    err.value = e.message
  }
}

function stopPlayback() {
  playing.value = false
  if (rafId) {
    cancelAnimationFrame(rafId)
    rafId = null
  }
}

function stepPlaybackLoop(ts) {
  if (!playing.value) return
  if (ts - lastTickMs >= 42) { // ~24 FPS real-time physical playback
    lastTickMs = ts
    const total = (rolloutCache.value?.frames?.length || state.value?.total_steps || 48) - 1
    if (step.value >= total) {
      stopPlayback()
      return
    }
    applyCachedStep(step.value + 1)
  }
  rafId = requestAnimationFrame(stepPlaybackLoop)
}

async function togglePlay() {
  if (playing.value) {
    stopPlayback()
    return
  }
  if (!rolloutCache.value || rolloutCache.value.method !== activeMethod.value) {
    await warmRollout(activeMethod.value)
  }
  const total = (rolloutCache.value?.frames?.length || state.value?.total_steps || 48) - 1
  if (step.value >= total) step.value = 0
  playing.value = true
  lastTickMs = performance.now()
  rafId = requestAnimationFrame(stepPlaybackLoop)
}

async function flushCameraDrag() {
  if (camInFlight || (Math.abs(pendingDx) < 1 && Math.abs(pendingDy) < 1)) return
  camInFlight = true
  const dx = pendingDx
  const dy = pendingDy
  pendingDx = 0
  pendingDy = 0
  try {
    const res = await request('mujoco', {}, {
      action: 'camera',
      dx,
      dy,
      with_frame: true,
      quality: 62,
    })
    applyFrame(res)
  } catch {
    // ignore transient drag error
  } finally {
    camInFlight = false
    if (Math.abs(pendingDx) >= 1 || Math.abs(pendingDy) >= 1) {
      flushCameraDrag()
    }
  }
}

function onPointerDown(e) {
  e.preventDefault()
  if (playing.value) stopPlayback()
  dragging = true
  lastX = e.clientX
  lastY = e.clientY
  window.addEventListener('pointermove', onPointerMove)
  window.addEventListener('pointerup', onPointerUp)
  window.addEventListener('pointercancel', onPointerUp)
}

function onPointerMove(e) {
  if (!dragging) return
  const dx = e.clientX - lastX
  const dy = e.clientY - lastY
  if (Math.abs(dx) + Math.abs(dy) < 2) return
  lastX = e.clientX
  lastY = e.clientY
  rolloutCache.value = null
  pendingDx += dx
  pendingDy += dy
  flushCameraDrag()
}

async function onPointerUp() {
  if (!dragging) return
  dragging = false
  window.removeEventListener('pointermove', onPointerMove)
  window.removeEventListener('pointerup', onPointerUp)
  window.removeEventListener('pointercancel', onPointerUp)
  if (studio.overview?.key && !rolloutCache.value) {
    try {
      const res = await request('mujoco', {}, { action: 'seek', step: step.value, method: activeMethod.value, with_frame: true, quality: 82 })
      applyFrame(res)
    } catch {
      // ignore
    }
  }
}

async function onWheel(e) {
  e.preventDefault()
  if (camInFlight) return
  camInFlight = true
  rolloutCache.value = null
  try {
    const res = await request('mujoco', {}, { action: 'camera', zoom: e.deltaY * 0.35, with_frame: true, quality: 72 })
    applyFrame(res)
  } finally {
    camInFlight = false
  }
}

watch(() => [props.code, seam.value, studio.overview?.key], () => {
  stopPlayback()
  step.value = 16
  syncSimulation(false)
})

watch(activeMethod, async () => {
  stopPlayback()
  rolloutCache.value = null
  await seekStep(step.value, false)
  warmRollout(activeMethod.value)
})

onMounted(() => {
  syncSimulation(false)
})

onUnmounted(() => {
  stopPlayback()
})

const metricRows = computed(() => {
  const m = state.value?.metrics
  if (!m) return []
  return Object.entries(methodLabels)
    .filter(([k]) => m[k] && k !== 'target')
    .map(([k, label]) => ({ key: k, label, ...m[k] }))
})
</script>

<template>
  <div class="mujoco-twin">
    <div class="agent-row" style="margin-bottom: 8px">
      <button class="primary" @click="togglePlay" :disabled="busy">
        {{ playing ? '暂停物理仿真' : buffering ? '缓冲物理轨迹中…' : '播放 MuJoCo 物理轨迹执行' }}
      </button>
      <label style="font-size: 12.5px">
        物理工件场景
        <select v-model="seam" :disabled="busy">
          <option value="groove_full">坡口全熔透工件</option>
          <option value="multi_fillet">多层多道角接工件</option>
          <option value="circular">圆弧环缝工件</option>
          <option value="inside_corner">连续阴阳角工件</option>
          <option value="vertical_up">立向上包角工件</option>
          <option value="gusset_full">结构牛腿全熔透工件</option>
        </select>
      </label>
      <label style="font-size: 12.5px">
        UR5 执行轨迹
        <select v-model="activeMethod" :disabled="busy">
          <option v-for="(label, k) in methodLabels" :key="k" :value="k">{{ label }}</option>
        </select>
      </label>
      <button class="textbtn" @click="cameraPreset('closeup')">近景工具特写</button>
      <button class="textbtn" @click="cameraPreset('global')">全局工作台</button>
      <button class="textbtn" @click="cameraPreset('topdown')">俯视对比</button>
      <button class="textbtn" @click="cameraPreset('side')">侧向姿态</button>
    </div>

    <div class="agent-row" style="margin-bottom: 6px" v-if="state && !state.offline">
      <label style="font-size: 12.5px; flex: 1">
        物理步进帧 {{ step + 1 }} / {{ state.total_steps || 48 }}
        （{{ step < 16 ? '前段历史引导' : '在线轨迹物理跟踪' }}）
        <input
          type="range"
          min="0"
          :max="Math.max((state.total_steps || 48) - 1, 1)"
          :value="step"
          @input="seekStep(Number($event.target.value))"
          style="width: 210px; vertical-align: middle"
        />
      </label>
      <span style="font-size: 12px; color: #285276">
        引擎：MuJoCo 4.0 / EGL 硬件物理引擎 · 拖拽画面可 360° 旋转视角 / 滚轮缩放
      </span>
    </div>

    <p v-if="err" class="error" role="alert">{{ err }}</p>

    <div
      class="mujoco-viewport"
      @mousedown.prevent
      @pointerdown="onPointerDown"
      @wheel="onWheel"
    >
      <img
        :src="frameSrc"
        alt="MuJoCo UR5 + 工具高保真数字孪生三维场景"
        draggable="false"
      />
      <div class="mujoco-overlay-legend">
        <span><i style="background:#17a34a"></i>真实参考轨迹</span>
        <span><i style="background:#0072bd"></i>经验先验快慢协同（本文）</span>
        <span><i style="background:#d95319"></i>无图消融</span>
        <span><i style="background:#7e2f8e"></i>大模型零样本</span>
        <span><i style="background:#eab308"></i>条件流匹配</span>
        <span><i style="background:#e11d48"></i>UR5 末端实测轨迹</span>
      </div>
    </div>

    <div v-if="state && !state.offline" class="study-scroll" style="margin-top: 10px">
      <table class="research-table">
        <thead>
          <tr>
            <th>工具尖端 TCP (X, Y, Z) / mm</th>
            <th>UR5 六关节角 q₁–q₆ / deg</th>
            <th>腕部六维力传感器</th>
            <th>碰撞与运动学安全门控</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>({{ state.eef_xyz_mm?.join(', ') }})</td>
            <td>{{ state.joints_deg?.join('°, ') }}°</td>
            <td>|F| = {{ fmt(state.wrist_force_n, 2) }} N · |a| = {{ fmt(state.imu_accel, 2) }} m/s²</td>
            <td>{{ state.safe ? '无碰撞 · 关节限位与奇异规避全部通过' : '触发防碰撞安全边界' }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="metricRows.length" class="study-scroll" style="margin-top: 10px">
      <table class="research-table">
        <caption>MuJoCo 物理工作空间多方法三维执行对比（含 6-DOF 逆运动学与动力学约束校核）</caption>
        <thead>
          <tr>
            <th>对比方法</th>
            <th>三维平均跟踪误差 ADE / mm ↓</th>
            <th>三维终点误差 FDE / mm ↓</th>
            <th>6-DOF 逆解可达率</th>
            <th>最大关节角速度 / (°/s)</th>
            <th>二阶平滑度 / mm ↓</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="row in metricRows"
            :key="row.key"
            :class="{ selected: row.key === activeMethod }"
            @click="activeMethod = row.key"
            style="cursor: pointer"
          >
            <th>{{ row.label }}</th>
            <td>{{ fmt(row.ade_3d_mm, 2) }}</td>
            <td>{{ fmt(row.fde_3d_mm, 2) }}</td>
            <td>{{ fmt(row.ik_feasible_pct, 1) }}%</td>
            <td>{{ fmt(row.max_joint_vel_deg_s, 1) }}</td>
            <td>{{ fmt(row.smoothness_mm, 3) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.mujoco-viewport {
  position: relative;
  width: 100%;
  max-width: 820px;
  border: 1px solid #94a3b8;
  background: #0f172a;
  cursor: grab;
  user-select: none;
  touch-action: none;
}
.mujoco-viewport:active {
  cursor: grabbing;
}
.mujoco-viewport img {
  display: block;
  width: 100%;
  height: auto;
}
.mujoco-overlay-legend {
  position: absolute;
  left: 10px;
  bottom: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  padding: 5px 10px;
  background: rgba(15, 23, 42, 0.78);
  color: #f8fafc;
  font-size: 11.5px;
  border-radius: 3px;
}
.mujoco-overlay-legend i {
  display: inline-block;
  width: 11px;
  height: 3.5px;
  margin-right: 5px;
  vertical-align: middle;
}
</style>
