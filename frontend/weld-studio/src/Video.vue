<script setup>
import { computed, ref, reactive, watch, onBeforeUnmount } from 'vue'
import {
  studio,
  useRecord,
  request,
  submit,
  recent,
  quality,
  fmt,
  url,
  primitives,
  fields,
  stageTitle,
} from './research.js'
import Plate from './Plate.vue'
import { series } from './paper.js'
import Pane from './Pane.vue'
import EvidenceGraph from './EvidenceGraph.vue'
import Process from './Process.vue'
import SpatialPlot from './SpatialPlot.vue'
const props = defineProps({ page: String })
const activeTime = ref(0)

const ov = computed(() => studio.overview)
const screen = ref(''),
  source = ref(''),
  video = ref(),
  index = ref(0),
  time = ref(0),
  overlay = ref(true),
  editing = ref(false)
const roi = ref(),
  msg = ref(''),
  error = ref(''),
  saving = ref(false),
  note = reactive({
    phase: 'during',
    start: 0,
    end: 0,
    text: '',
    reason: '',
    condition: '',
    reviewer: '',
    primitive: 'advance',
    reviewed: false,
  })
let anchor, callback, current
const clips = computed(() =>
  ov.value.clips.filter(
    (r) =>
      (!screen.value || r.quality === screen.value) && (!source.value || source.value === r.source_id),
  ),
)
const sources = computed(() =>
  Array.from(new Map(ov.value.clips.map((r) => [r.source_id, r.title])).entries()),
)
const {
  data: v,
  error: fetchError,
  reload,
} = useRecord('clip', () => (clips.value.length ? { id: studio.clip } : null))
const { data: segmentation, error: detError } = useRecord('detection', () =>
  v.value ? { id: v.value.id, time: activeTime.value } : null,
)
let timer
watch(time, (n) => {
  if (!video.value?.paused) return
  clearTimeout(timer)
  timer = setTimeout(() => (activeTime.value = n), 135)
})
function showAt(t, back) {
  if (video.value) video.value.pause()
  jump(t)
  activeTime.value = t
  if (back) document.getElementById('input-video')?.scrollIntoView({ behavior: 'smooth' })
}
const trackPanels = computed(() => {
  const rows = v.value?.tracking?.measured || [],
    axes = ['u', 'v']
  return axes.map((name, j) => ({
    title: ['水平坐标', '垂直坐标'][j],
    xlabel: 'Time / s',
    ylabel: name + ' / px',
    lines: ['原始观测', '光流校正', '五点中值'].slice(0, v.value?.profile ? 3 : 1).map((n, i) =>
      series(
        n,
        rows.map((r) => [r[0], r[2 * i + j + 1]]),
        [4, 1, 0][i],
        { width: i === 2 ? 2.9 : 2.3 },
      ),
    ),
  }))
})
const profile = computed(
  () =>
    v.value?.profile?.map((p, i) => [
      v.value.span[0] + ((v.value.span[1] - v.value.span[0]) * i) / (v.value.profile.length - 1),
      ...p,
    ]) || [],
)
const motionPanels = computed(() => {
  const a = profile.value
  if (!a.length) return []
  const speed = a.map(([t, s, d], j) => {
    const left = a[Math.max(0, j - 1)],
      right = a[Math.min(a.length - 1, j + 1)]
    const dt = right[0] - left[0]
    return [t, (right[1] - left[1]) / dt, (right[2] - left[2]) / dt]
  })
  const make = (title, ylabel, data, xlabel = 'Time / s', options = {}) => ({
    title,
    xlabel,
    ylabel,
    lines: [series('实际观测', data, 0, { width: 2.65 })],
    ...options,
  })
  const channel = (data, i) => data.map((p) => [p[0], p[i]])
  return [
    make('局部轨迹', 'Transverse / L', v.value.profile, 'Longitudinal / L', { marks: [0.3, 0.7] }),
    make('纵向推进', 's / L', channel(a, 1)),
    make('横向摆动', 'd / L', channel(a, 2)),
    make('纵向速度', '(ds/dt) / L (s⁻¹)', channel(speed, 1)),
    make('横向速度', '(dd/dt) / L (s⁻¹)', channel(speed, 2)),
    make(
      '平面速率',
      'Speed / L (s⁻¹)',
      speed.map(([t, x, y]) => [t, Math.hypot(x, y)]),
    ),
  ]
})
const temporal = computed(() => {
  const rows = v.value?.tracking?.measured || []
  if (!rows.length) return null
  const slope =
    Math.max(
      1,
      ...[1, 2].map((k) => Math.max(...rows.map((x) => x[k])) - Math.min(...rows.map((x) => x[k]))),
    ) / (rows.at(-1)[0] - rows[0][0] || 1)
  const traces = [
    { name: '观测中心', color: '#667d93', width: 1.7, data: rows.map((x) => [x[1], x[2], x[0]]) },
  ]
  if (v.value.profile)
    traces.push({
      name: '五点中值',
      color: '#0072bd',
      width: 2.7,
      data: rows.map((x) => [x[5], x[6], x[0]]),
    })
  return { traces, slope }
})
const activeROI = computed(() => v.value?.tracking?.roi || roi.value)
watch([screen, source], () => {
  if (clips.value.length && !clips.value.find((r) => r.id === studio.clip))
    studio.clip = clips.value[0].id
})
const where = computed(() => clips.value.findIndex((c) => c.id === studio.clip))

function next(d) {
  const rows = clips.value
  studio.clip = rows[(where.value + d + rows.length) % rows.length].id
}
function restore(phase) {
  const n = v.value?.notes.latest[phase]
  Object.assign(note, {
    phase,
    start: 0,
    end: Math.max(0, Number(fmt(v.value.end - v.value.start, 2))),
    text: '',
    condition: '',
    reason: '',
    primitive: 'advance',
    reviewed: false,
  })
  if (n) for (const k of Object.keys(note)) note[k] = n[k]
}
watch(v, (r) => {
  cancel()
  clearTimeout(timer)
  time.value = 0
  activeTime.value = r?.span?.[0] || 0
  editing.value = false
  if (!r) return
  error.value = ''
  roi.value =
    r.roi ||
    r.region_review?.roi ||
    (r.source_id === 'h1' ? [0.51, 0.51, 0.99, 0.97] : [0.04, 0.04, 0.96, 0.93])
  restore(note.phase)
})
watch(
  () => studio.clip,
  () => (msg.value = ''),
)
watch(recent, (j) => {
  if (j?.job === 'extract' && j.output === studio.clip && j.status === 'complete') {
    screen.value = ''
    reload()
    msg.value = '已按新工作区分析，原始记录保留。'
  }
})
function jump(t) {
  if (video.value) {
    video.value.currentTime = t
    time.value = t
  }
}
function cancel() {
  if (current && callback != null) current.cancelVideoFrameCallback?.(callback)
  callback = null
}
function play() {
  cancel()
  current = video.value
  if (!current?.requestVideoFrameCallback) return
  const onFrame = (now, info) => {
    if (!current || current.paused) return
    time.value = info.mediaTime
    callback = current.requestVideoFrameCallback(onFrame)
  }
  callback = current.requestVideoFrameCallback(onFrame)
}
onBeforeUnmount(() => {
  clearTimeout(timer)
  cancel()
  video.value?.pause()
})
const mark = computed(() => {
  const pts = v.value?.points || []
  let j = 0
  while (j + 1 < pts.length && Math.abs(pts[j + 1][0] - time.value) < Math.abs(pts[j][0] - time.value))
    j++
  return pts.length && Math.abs(pts[j][0] - time.value) < 0.18 ? { p: pts[j], index: j } : null
})
const width = ref(1),
  height = ref(1)
function loaded() {
  width.value = video.value.videoWidth
  height.value = video.value.videoHeight
  if (v.value?.span?.[0]) jump(v.value.span[0])
}
const path = computed(() =>
  (v.value?.points || [])
    .filter((p) => p[0] <= time.value + 0.015)
    .map(
      ([t, x, y], i, a) =>
        (i === 0 || t - a[i - 1][0] > 0.24 ? 'M' : 'L') +
        fmt(x * width.value, 2) +
        ' ' +
        fmt(y * height.value, 2),
    )
    .join(''),
)
function point(e) {
  const el = e.currentTarget.getBoundingClientRect()
  return [
    Math.max(0, Math.min(1, (e.clientX - el.x) / el.width)),
    Math.max(0, Math.min(1, (e.clientY - el.y) / el.height)),
  ]
}
function begin(e) {
  if (!editing.value) return
  e.preventDefault()
  e.currentTarget.setPointerCapture(e.pointerId)
  anchor = point(e)
}
function draw(e) {
  if (!anchor || !editing.value) return
  let [x, y] = point(e),
    [a, b] = anchor
  roi.value = [Math.min(x, a), Math.min(y, b), Math.max(x, a), Math.max(y, b)]
}
async function extract() {
  error.value = msg.value = ''
  const [x, y, a, b] = roi.value
  if (a - x < 0.04 || b - y < 0.04) {
    error.value = '请重新框选清晰的操作区域。'
    return
  }
  try {
    await submit({ job: 'extract', id: studio.clip, roi: roi.value })
    editing.value = false
  } catch (e) {
    error.value = e.message
  }
}
async function annotate() {
  error.value = msg.value = ''
  saving.value = true
  try {
    const n = await request('note', {}, { id: studio.clip, ...note })
    msg.value = n.trainable ? '已记录，将作为下一轮微调的文字监督。' : '已保存本次标注，未加入训练组。'
    reload()
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}
</script>
<template>
  <h1>操作经验提炼</h1>
  <Process
    goal="提取焊工的推进、摆动和停留特征"
    problem="弧光、遮挡和镜头运动干扰工作点跟踪"
    input="焊接视频、片段描述、仿真工况对"
    output="二维观测轨迹、动作特征、操作经验图谱"
  />
  <section id="input-video">
    <h2>01　焊接视频</h2>
    <div class="controls filters">
      <select aria-label="筛选视频来源" v-model="source">
        <option value="">全部来源</option>
        <option v-for="[k, t] in sources" :key="k" :value="k">{{ k }} · {{ t }}</option>
      </select>
      <select aria-label="筛选跟踪状态" v-model="screen">
        <option value="">全部状态</option>
        <option v-for="(t, k) in quality" :key="k" :value="k">
          {{ t }} · {{ ov.clips.filter((r) => r.quality === k).length }}
        </option>
      </select>
      <select class="choose" aria-label="示范片段" v-model="studio.clip">
        <option v-for="c in clips" :value="c.id" :key="c.id">
          {{ c.source_id }} · {{ fmt(c.start, 1) }}–{{ fmt(c.end, 1) }} s · {{ c.process }}
        </option>
      </select>
      <div class="seg">
        <button @click="next(-1)" :disabled="!clips.length" aria-label="上一段">←</button
        ><button @click="next(1)" :disabled="!clips.length" aria-label="下一段">→</button>
      </div>
    </div>
  </section>
  <p v-if="!clips.length">
    此来源没有符合筛选条件的片段。<button class="textbtn" @click="source = screen = ''">清除筛选</button>
  </p>
  <p v-if="fetchError || error" class="error" role="alert">{{ fetchError || error }}</p>
  <p v-if="msg" class="notice" role="status">{{ msg }}</p>
  <template v-if="v">
    <Pane :title="where + 1 + ' / ' + clips.length + '　' + quality[v.quality]">
      <template #tools>
        <label class="inline"><input type="checkbox" v-model="overlay" />观测轨迹</label>
        <button
          class="textbtn"
          @click="
            () => {
              video.pause()
              editing = !editing
            }
          "
        >
          {{ editing ? '结束框选' : '框选工作区' }}
        </button>
        <button v-if="v.span" class="textbtn" @click="jump(v.span[0])">有效段</button>
        <button :disabled="!!studio.busy" class="textbtn" @click="extract">重新提取</button>
        <a v-if="studio.history.captions?.some((row) => row.id === v.id)" href="#training">图文样本</a>
      </template>
      <div class="film">
        <div
          class="screen"
          :style="{
            aspectRatio: width > 1 ? width + '/' + height : '16/9',
            width: width > 1 ? 'min(100%,' + (57 * width) / height + 'vh)' : '100%',
          }"
        >
          <video
            ref="video"
            preload="auto"
            controls
            playsinline
            muted
            :src="url('video', { id: v.id })"
            @loadedmetadata="loaded"
            @play="play"
            @pause="
              () => {
                cancel()
                activeTime = time
              }
            "
            @timeupdate="time = $event.target.currentTime"
            @seeking="time = $event.target.currentTime"
            @error="error = '视频加载失败，请检查素材索引。'"
          ></video>
          <svg
            v-if="overlay || editing"
            :viewBox="'0 0 ' + width + ' ' + height"
            :class="{ editing }"
            @pointerdown="begin"
            @pointermove="draw"
            @pointerup="anchor = null"
            @pointercancel="anchor = null"
          >
            <g v-if="overlay">
              <path :d="path" fill="none" stroke="#0d3048" :stroke-width="width * 0.005" />
              <path :d="path" fill="none" stroke="#75ffd6" :stroke-width="width * 0.0028" />
              <circle
                v-if="mark"
                :cx="mark.p[1] * width"
                :cy="mark.p[2] * height"
                :r="width * 0.0105"
                fill="none"
                stroke="#ffde55"
                :stroke-width="0.003 * width"
              />
            </g>
            <rect
              v-if="!editing && overlay && activeROI"
              :x="activeROI[0] * width"
              :y="activeROI[1] * height"
              :width="(activeROI[2] - activeROI[0]) * width"
              :height="(activeROI[3] - activeROI[1]) * height"
              stroke="#8fe4ec"
              fill="none"
              :stroke-width="0.0018 * width"
              stroke-dasharray="6 5"
            />
            <rect
              v-if="editing && roi"
              :x="roi[0] * width"
              :y="roi[1] * height"
              :width="(roi[2] - roi[0]) * width"
              :height="(roi[3] - roi[1]) * height"
              stroke="#84cdfd"
              fill="#68caff18"
              :stroke-width="0.004 * width"
              stroke-dasharray="6 5"
            />
          </svg>
        </div>
      </div>
      <template #caption v-if="editing">拖选工作区后点击重新提取</template>
    </Pane>

    <div class="explanation" :class="{ single: !v.notes.revisions }">
      <div>
        <b>片段描述</b>
        <p>{{ v.caption }}</p>
      </div>
      <div v-if="v.notes.revisions">
        <b>专家讲解</b>
        <p v-for="n in v.notes.latest" :key="n.revision">
          <button
            @click="
              () => {
                showAt(n.start, true)
                restore(n.phase)
              }
            "
          >
            {{ fmt(n.start) }}–{{ fmt(n.end) }} s
          </button>
          {{ n.text }}　{{ n.reviewed ? '已复核' : '待复核' }}
        </p>
      </div>
    </div>
    <details>
      <summary>标注专家讲解</summary>
      <form @submit.prevent="annotate">
        <div class="formgrid">
          <label
            >阶段<select :value="note.phase" @change="restore($event.target.value)">
              <option v-for="(label, k) in stageTitle" :value="k">{{ label }}</option>
            </select></label
          >
          <label
            >动作基元<select v-model="note.primitive">
              <option v-for="(name, k) in primitives" :value="k">{{ name }}</option>
            </select></label
          >
          <div class="controls">
            <label
              >起点 / s<input
                required
                type="number"
                min="0"
                step=".01"
                v-model.number="note.start" /></label
            ><button type="button" class="textbtn" @click="note.start = +fmt(time)">取当前帧</button>
          </div>
          <div class="controls">
            <label
              >终点 / s<input
                required
                type="number"
                min=".01"
                step=".01"
                v-model.number="note.end" /></label
            ><button type="button" class="textbtn" @click="note.end = +fmt(time)">取当前帧</button>
          </div>
          <label>条件变化<input required maxlength="200" v-model="note.condition" /></label
          ><label>记录人标识<input required v-model="note.reviewer" maxlength="50" /></label>
          <label
            >讲解原文<textarea rows="3" v-model="note.text" required maxlength="700"></textarea>
          </label>
          <label
            >判断依据<textarea rows="3" v-model="note.reason" required maxlength="500"></textarea>
          </label>
        </div>
        <div class="controls">
          <label><input type="checkbox" v-model="note.reviewed" />已经专家复核</label>
          <button class="primary" :disabled="saving">保存标注</button>
          <span>{{ v.split === 'train' ? '复核后用于下一轮文字监督' : '非训练组，仅记录' }}</span>
        </div>
      </form>
    </details>

    <section class="chapter" id="detect">
      <h2>02　工作点跟踪</h2>

      <div class="controls">
        <button @click="showAt(time)">分析当前帧</button>
        <input
          aria-label="逐帧查看"
          type="range"
          min="0"
          :max="v.end - v.start"
          :step="1 / (segmentation?.fps || 12)"
          :value="time"
          @input="
            ($event) => {
              video.pause()
              jump(+$event.target.value)
            }
          "
        />
        <span>片段 {{ fmt(time) }} s</span>
      </div>
      <p v-if="detError" class="error">{{ detError }}</p>
      <div v-if="segmentation" class="core-strip">
        <figure
          v-for="([k, name], j) in [
            ['colour', '(a) 原始工作区'],
            ['response', '(b) 高亮响应'],
            ['mask', '(c) 候选连通域'],
          ]"
        >
          <svg
            :viewBox="'0 0 ' + segmentation.width + ' ' + segmentation.height"
            role="img"
            :aria-label="name"
          >
            <image :href="segmentation[k]" :width="segmentation.width" :height="segmentation.height" />
            <circle
              v-if="j === 2 && segmentation.point"
              :cx="segmentation.point[0]"
              :cy="segmentation.point[1]"
              fill="none"
              stroke="#ffab23"
              :r="segmentation.width * 0.045"
              :stroke-width="segmentation.width * 0.007"
            />
          </svg>
          <figcaption>{{ name }}</figcaption>
        </figure>
      </div>
      <p class="caption" v-if="segmentation">
        第 {{ segmentation.frame + 1 }} 帧 · {{ fmt(segmentation.time) }} s　峰值
        {{ segmentation.peak }} / 255　候选 {{ segmentation.components }} 个　{{
          segmentation.point ? '有效观测' : '无可靠点'
        }}
      </p>
      <Pane
        v-if="v.tracking?.measured.length"
        title="图像坐标的时序变化"
        :name="v.id + '-image-plane'"
        graphic
      >
        <Plate :panels="trackPanels" :columns="2" interactive @seek="(p) => showAt(p.x)" />
      </Pane>
      <p v-else class="notice">此段没有连续可靠的观测点。{{ v.reason }}</p>
      <Pane v-if="temporal" title="视频工作点的时空轨迹" graphic
        ><SpatialPlot
          :traces="temporal.traces"
          :index="mark?.index ?? 0"
          :axes="['u (px)', 'v (px)', 't (s)']"
          :scale="[1, 1, temporal.slope]"
      /></Pane>
    </section>
    <section class="chapter" id="decompose" v-if="v.profile">
      <h2>03　动作分解</h2>
      <template v-if="v.profile">
        <Pane title="工作点的相对运动" :name="v.id + '-motion'" graphic>
          <Plate
            :panels="motionPanels"
            :legend="false"
            interactive
            @seek="(p) => showAt(profile[p.index][0])"
          />
        </Pane>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>纵向区间</th>
                <th v-for="s in fields.slice(0, 4)" :key="s">{{ s }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(values, k, i) in v.features" :key="k">
                <td>{{ ['前 30%', '中间 40%', '后 30%'][i] }}</td>
                <td v-for="val in Object.values(values).slice(0, 4)">{{ fmt(val, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
    </section>
    <section class="chapter" id="net">
      <h2>{{ v.profile ? '04' : '03' }}　视频观测图谱</h2>

      <EvidenceGraph :row="v" @jump="showAt" />
      <div class="next"><a href="#pairs">查看仿真配对经验图谱 →</a></div>
    </section>
  </template>
</template>
<style scoped>
.explanation {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 35px;
}
.explanation.single {
  grid-template-columns: 1fr;
}
.explanation p {
  margin: 4px 0;
}
.core-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
}
.core-strip svg {
  width: 100%;
  height: clamp(130px, 14vw, 230px);
  background: #090d12;
  display: block;
}
.core-strip figcaption {
  text-align: center;
  font-weight: 500;
  color: var(--ink);
}
@media (max-width: 700px) {
  .core-strip,
  .explanation {
    grid-template-columns: 1fr;
  }
  .core-strip svg {
    height: 200px;
  }
}

.filters select {
  max-width: 24%;
}
.filters .choose {
  max-width: 45%;
  flex: 1;
}
.film {
  background: #0d1924;
  border-radius: 6px;
  overflow: hidden;
}
.screen {
  margin: auto;
  position: relative;
}
.screen video,
.screen svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
.screen svg {
  pointer-events: none;
}
.screen svg.editing {
  touch-action: none;
  pointer-events: auto;
  cursor: crosshair;
}
:deep(.figure.wide) .screen {
  width: auto !important;
  height: min(74vh, 55vw);
}
@media (max-width: 800px) {
  .filters select,
  .filters .choose {
    max-width: 100%;
  }
  .filters .choose {
    min-width: 154px;
  }
}
</style>
