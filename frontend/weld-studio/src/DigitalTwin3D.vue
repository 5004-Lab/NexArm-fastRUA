<script setup>
import { ref, computed, watch, onMounted, onUnmounted, shallowRef } from 'vue'
import { request, fmt, csv } from './research.js'
import { sceneData, createScene } from './twinScene.js'
const props = defineProps({
  code: String,
  observed: Array,
  target: Array,
  pred: Array,
  control: Array,
  vlm: Array,
  flow: Array,
  transformer: Array,
  times: Array,
})
const labels = {
  pred: '图条件策略',
  target: '观测映射',
  control: '独立无图',
  flow: '条件流匹配',
  vlm: 'Qwen3-VL',
  transformer: 'Transformer',
}
const tracks = computed(() =>
  Object.fromEntries(
    Object.keys(labels)
      .filter((k) => props[k]?.length === 32)
      .map((k) => [k, props[k]]),
  ),
)
const canvas = ref(),
  seam = ref('groove_full'),
  method = ref('pred'),
  st = shallowRef(),
  message = ref(''),
  error = ref(''),
  playing = ref(true),
  speed = ref(1),
  frame = ref(0),
  fps = ref(0),
  reduced = ref(false)
const path = computed(() => st.value?.q_paths?.[method.value])
const index = computed(() => Math.round(frame.value))
const pose = computed(() => path.value?.[index.value])
const metric = computed(() => st.value?.metrics?.[method.value])
const cache = new Map()
let viewer,
  cancel,
  raf,
  clock,
  elapsed = 0,
  visible = false,
  nFrames = 0,
  stamp = 0,
  cursor = 0,
  currentView = 'full'
const joints = new Float64Array(6)
function draw(d) {
  if (!path.value || !viewer) return
  const a = Math.floor(d),
    b = Math.min(a + 1, path.value.length - 1)
  for (let j = 0; j < 6; j++)
    joints[j] = path.value[a][j] + (path.value[b][j] - path.value[a][j]) * (d - a)
  viewer.pose(joints, d)
  cursor = d
}
function tick(ms) {
  raf = 0
  if (!playing.value || !visible || !path.value || !viewer || document.hidden) return
  const dt = st.value.step_seconds * 1000
  elapsed = (elapsed + (clock == null ? 0 : ms - clock) * speed.value) % (path.value.length * dt)
  clock = ms
  draw(Math.min(elapsed / dt, path.value.length - 1))
  if (Math.round(cursor) !== index.value) frame.value = cursor
  if (stamp && ms - stamp > 800) {
    fps.value = Math.round((1000 * Math.max(1, nFrames - 1)) / (ms - stamp))
    viewer.adjustQuality(fps.value)
    stamp = ms
    nFrames = 1
  }
  if (!stamp) stamp = ms
  nFrames++
  raf = requestAnimationFrame(tick)
}
function resume() {
  cancelAnimationFrame(raf)
  clock = null
  stamp = 0
  nFrames = 0
  const active = !!(playing.value && visible && !document.hidden && path.value && viewer)
  viewer?.setPlayback(active)
  if (active) raf = requestAnimationFrame(tick)
}
function seek(d) {
  playing.value = false
  elapsed = d * st.value.step_seconds * 1000
  frame.value = d
  draw(d)
}
function view(key) {
  currentView = key
  viewer?.view(key)
}
function apply(resetView = true) {
  if (!st.value || !viewer || !path.value) return
  viewer.tracks(st.value, method.value)
  frame.value = elapsed = 0
  draw(0)
  if (resetView) view(currentView)
  resume()
}
function save() {
  csv(props.code + '-' + method.value + '-fk', [
    [
      't_sim_s',
      'stage',
      'x_mm',
      'y_mm',
      'z_mm',
      ...Array.from({ length: 6 }, (_, i) => 'J' + (i + 1) + '_rad'),
    ],
    ...path.value.map((q, i) => [
      i * st.value.step_seconds,
      i < st.value.prefix_steps ? 'prefix' : 'forecast',
      ...st.value.tip_trajectories_3d[method.value][i].map((v) => 1000 * v),
      ...q,
    ]),
  ])
}
async function sync() {
  cancel?.abort()
  const ctl = (cancel = new AbortController())
  cancelAnimationFrame(raf)
  viewer?.setPlayback(false)
  st.value = null
  error.value = ''
  message.value = '读取三维模型…'
  const input = { observed: props.observed, tracks: tracks.value }
  const key = JSON.stringify([seam.value, props.code, input])
  try {
    const [model, pool] = await Promise.all([
      sceneData('view'),
      sceneData(seam.value === 'groove_full' ? 'paths' : 'paths-' + seam.value).catch(() => ({})),
    ])
    if (ctl.signal.aborted) return
    if (!viewer) viewer = createScene(canvas.value, model)
    reduced.value = viewer.reduced
    const entry = pool[props.code]
    let packet = cache.get(key)
    if (
      !packet &&
      entry?.packet?.weld_mode === seam.value &&
      entry &&
      JSON.stringify(entry.observed) === JSON.stringify(input.observed) &&
      Object.keys(input.tracks).every(
        (k) => JSON.stringify(entry.tracks[k]) === JSON.stringify(input.tracks[k]),
      )
    )
      packet = entry.packet
    if (!packet) {
      message.value = 'MuJoCo 正在求解关节轨迹…'
      packet = await request(
        'mujoco',
        {},
        {
          action: 'simulate',
          method: 'pred',
          code: props.code,
          ...input,
          seam: seam.value,
          execute: false,
          with_frame: false,
        },
        ctl.signal,
      )
    }
    if (ctl.signal.aborted) return
    if (!packet?.q_paths?.pred) throw Error('未取得有效的六轴解')
    if (cache.size >= 12) cache.delete(cache.keys().next().value)
    cache.set(key, packet)
    st.value = packet
    if (!path.value) method.value = 'pred'
    message.value = ''
    apply()
  } catch (e) {
    if (!ctl.signal.aborted) {
      message.value = ''
      error.value = e.message
    }
  }
}
let observer
watch([seam, () => props.code, () => props.pred], sync)
watch(method, () => apply(false))
watch(playing, resume)
onMounted(() => {
  observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    resume()
  })
  observer.observe(canvas.value)
  document.addEventListener('visibilitychange', resume)
  sync()
})
onUnmounted(() => {
  cancel?.abort()
  observer?.disconnect()
  document.removeEventListener('visibilitychange', resume)
  cancelAnimationFrame(raf)
  viewer?.dispose()
})
</script>
<template>
  <section class="twin-viewport">
    <div class="agent-row">
      <label
        >接头
        <select v-model="seam" :disabled="!st">
          <option v-for="w in st?.workpieces || [{ id: seam, label: '载入中' }]" :value="w.id">
            {{ w.label }}
          </option>
        </select></label
      >
      <select aria-label="孪生策略" v-model="method" :disabled="!st">
        <option v-for="(_, k) in tracks" :value="k">{{ labels[k] }}</option>
      </select>
      <button
        v-for="(v, k) in { full: '全景', tip: '局部', top: '俯视', side: '侧视' }"
        @click="view(k)"
      >
        {{ v }}
      </button>
      <button class="textbtn" :disabled="!path" @click="save">导出 CSV</button>
    </div>
    <div class="viewport">
      <canvas ref="canvas" aria-label="UR5e 仿真视图，鼠标拖动旋转、滚轮缩放、右键平移"></canvas>
      <div v-if="message || error" class="wait">
        {{ message || error }} <button v-if="error" @click="sync">重新载入</button>
      </div>
      <span v-else
        >UR5e　·　MuJoCo {{ reduced ? '关节骨架回放' : '运动学回放' }}　{{
          playing && fps ? fps + ' fps' : ''
        }}</span
      >
    </div>
    <template v-if="path && pose">
      <div class="agent-row">
        <button class="primary" @click="playing = !playing">{{ playing ? '暂停' : '播放' }}</button>
        <input
          aria-label="仿真进度"
          style="flex: 1"
          type="range"
          min="0"
          :max="path.length - 1"
          :value="index"
          @input="seek(+$event.target.value)"
        />
        {{ fmt(index * st.step_seconds, 2) }} s
        <select v-model.number="speed" aria-label="播放速度">
          <option v-for="v in [0.25, 0.5, 1, 2]" :value="v">{{ v }}×</option>
        </select>
      </div>
      <p class="readout">
        <b>{{ index < st.prefix_steps ? '观测段' : '预测段' }}</b
        >　关节角 / °　{{ pose.map((v) => fmt((v * 180) / Math.PI, 1)).join('　') }}　　TCP / mm　{{
          st.tip_trajectories_3d[method][index].map((v) => fmt(v * 1000, 1)).join('　')
        }}
      </p>
      <p class="readout">
        映射参照偏差　ADE {{ metric.ade_3d_mm }} mm　FDE {{ metric.fde_3d_mm }} mm　逆解关键点通过率
        {{ metric.ik_feasible_pct }}%　<span style="color: #0072bd">蓝色 期望</span>　<span
          style="color: #b9430c"
          >橙色 正解</span
        >　虚线 参照
      </p>
    </template>
  </section>
</template>
<style scoped>
.viewport {
  position: relative;
  isolation: isolate;
}
canvas {
  display: block;
  width: 100%;
  height: clamp(315px, 46vh, 600px);
  cursor: grab;
  touch-action: none;
}
canvas:active {
  cursor: grabbing;
}
.viewport span {
  pointer-events: none;
}
:global(.wide) .viewport canvas {
  height: calc(100vh - 272px);
}
.viewport span,
.wait {
  position: absolute;
  left: 12px;
  top: 12px;
  padding: 6px 10px;
  background: #ffffffeb;
  color: #23445c;
  font: 14px system-ui;
}
.wait {
  inset: 0;
  display: grid;
  place-content: center;
  text-align: center;
}
.readout {
  font-size: 14px;
  line-height: 1.8;
  margin: 6px 0;
}
</style>
