<script setup>
import { computed, ref, watch, onBeforeUnmount } from 'vue'
import { studio, useRecord, submit, recent, fmt, url, videoNo, rememberVideo, csv } from './research.js'
import { compareVideo } from './videoNumbers.js'
import { previewSampler } from './videoMatte.js'
import SceneReading from './SceneReading.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'
import Pane from './Pane.vue'

import SpatialPlot from './SpatialPlot.vue'
const props = defineProps({ tracking: Boolean })

const ov = computed(() => studio.overview)
const teaching = computed(
  () => ov.value.clips.find((c) => c.id === studio.clip)?.dataset === 'teaching',
)
const catalog = computed(() =>
  ov.value.clips
    .filter((c) => (c.dataset === 'teaching') === teaching.value)
    .map((c) => ({ ...c, number: videoNo(c.id) }))
    .sort(compareVideo),
)
const modes = [
  ['video', '画面'],
  ['audio', '语音'],
  ['subtitles', '字幕'],
]
const done = computed(() =>
  Object.fromEntries(modes.map(([key]) => [key, new Set(studio.jobs.scenes?.[key]?.done || [])])),
)
const has = (r, key) => done.value[key].has(r.id)
const totals = computed(() => {
  const all = catalog.value
  return [
    [teaching.value ? '教学视频' : '研究片段', all.length, teaching.value ? '部' : '段'],
    ['总时长', fmt(all.reduce((sum, c) => sum + c.end - c.start, 0) / 3600, 2), 'h'],
    ...modes.map(([k], i) => [
      ['画面解析', '语音转写', '字幕识别'][i],
      all.filter((c) => has(c, k)).length,
      teaching.value ? '部' : '段',
    ]),
  ]
})
const metrics = computed(() =>
  totals.value.map(([name, value, unit], i) => ({
    name,
    value,
    unit,
    percent: i > 1 && catalog.value.length ? (value / catalog.value.length) * 100 : null,
  })),
)
const screen = ref(''),
  source = ref(''),
  query = ref(''),
  video = ref(),
  time = ref(0),
  overlay = ref(true),
  editing = ref(false)
const roi = ref(),
  msg = ref(''),
  error = ref('')
let anchor, callback, current
const clips = computed(() => {
  const term = query.value.trim().toLowerCase()
  return catalog.value.filter(
    (r) =>
      (!source.value || r.folder === source.value) &&
      (!screen.value ||
        (screen.value === 'complete' ? modes.every(([k]) => has(r, k)) : has(r, screen.value))) &&
      (!term || r.number.toLowerCase().includes(term)),
  )
})
const folders = computed(() => Array.from(new Set(catalog.value.map((c) => c.folder))).sort())
function clearFilters() {
  query.value = screen.value = source.value = ''
}
const duration = (t) => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0')
const selected = computed(() => (clips.value.some((c) => c.id === studio.clip) ? studio.clip : ''))
const currentNumber = computed(() => videoNo(studio.clip))
function exportCatalog() {
  csv(teaching.value ? 'teaching-index' : 'research-index', [
    ['视频编号', '时长 / s', ...modes.map(([, label]) => label)],
    ...clips.value.map((r) => [
      r.number,
      fmt(r.end - r.start),
      ...modes.map(([k]) => (has(r, k) ? '已完成' : '—')),
    ]),
  ])
}
const {
  data: raw,
  error: fetchError,
  reload,
} = useRecord('clip', () => (selected.value ? { id: selected.value } : null))
const evidence = computed(() => studio.report?.clips.find((c) => c.id === studio.clip))
const spanIndex = ref(0)
const run = computed(() => evidence.value?.intervals[spanIndex.value] || evidence.value?.intervals[0])
const segments = computed(() => evidence.value?.segments.filter((p) => p.run === spanIndex.value) || [])
const v = computed(() => {
  const a = raw.value
  if (!a || a.id !== studio.clip) return null
  const span = run.value
  const q = segments.value.flatMap((s) => s.curve)
  return {
    ...a,
    tracking: span,
    roi: span?.roi || evidence.value?.roi || [0, 0, 1, 1],
    points: span?.trace || [],
    span: span ? [span.start, span.end] : null,
    profile: q.length ? q.map((p) => p.slice(1)) : null,
  }
})
watch(
  () => studio.clip,
  () => {
    spanIndex.value = 0
    if (!clips.value.some((c) => c.id === studio.clip)) clearFilters()
  },
)
watch(
  () => studio.seek,
  (request) => {
    if (!request) return
    clearFilters()
    if (video.value && raw.value?.id === request.id) goTo(request.time)
  },
)
function goTo(t) {
  stopTime = null
  const k = evidence.value?.intervals.findIndex((s) => s.start <= t && s.end >= t)
  if (k >= 0) spanIndex.value = k
  showAt(t, true)
  studio.seek = null
}
let stopTime
function replay(w) {
  goTo(w.start)
  stopTime = w.end
  video.value?.play()?.catch(() => {})
}
watch(time, (n) => {
  if (stopTime != null && n >= stopTime) {
    stopTime = null
    video.value?.pause()
  }
  if (!video.value?.paused) {
    const s = evidence.value?.intervals.findIndex((span) => n >= span.start && n <= span.end)
    if (s >= 0) spanIndex.value = s
  }
})
function showAt(t, back) {
  if (video.value) video.value.pause()
  jump(t)
  if (back && video.value) {
    const bounds = video.value.getBoundingClientRect()
    if (bounds.top < 57 || bounds.bottom > window.innerHeight)
      video.value.scrollIntoView({ block: 'center', behavior: 'smooth' })
  }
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
const profile = computed(() => segments.value.flatMap((s) => s.curve))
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
    make('局部轨迹', 'Transverse / L', v.value.profile, 'Longitudinal / L'),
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
watch(teaching, clearFilters)
watch([screen, source, query], () => {
  if (clips.value.length && !clips.value.find((r) => r.id === studio.clip))
    studio.clip = clips.value[0].id
})
const where = computed(() => clips.value.findIndex((c) => c.id === studio.clip))
const page = ref(0)
const pageSize = 10
const pages = computed(() => Math.ceil(clips.value.length / pageSize))
const visible = computed(() => clips.value.slice(page.value * pageSize, (page.value + 1) * pageSize))
watch(
  [where, screen, source, query],
  () => {
    page.value = Math.max(0, Math.floor(where.value / pageSize))
  },
  { immediate: true },
)

watch(
  [selected, teaching],
  ([id, library]) => {
    if (id && !props.tracking) rememberVideo(library ? 'teaching' : 'experience', id)
  },
  { immediate: true },
)
function motionLink() {
  studio.motionId = selected.value
  studio.motionIndex = -1
  location.hash = 'techniques'
}
watch(raw, () => {
  stopTime = null
  matte.value = null
  const r = v.value
  cancel()
  time.value = 0
  editing.value = false
  if (!r) return
  error.value = ''
  roi.value = r.roi
})
watch(
  () => studio.clip,
  () => (msg.value = ''),
)
watch(recent, (j) => {
  if (j?.job === 'extract' && j.source === studio.clip && j.status === 'complete') {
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
const samplePreview = previewSampler()
const matte = ref(null)
function readMatte() {
  if (!props.tracking && !v.value?.points.length) matte.value = samplePreview(video.value)
}
const aspect = computed(
  () =>
    (width.value / height.value) *
    (matte.value ? (1 - 2 * matte.value.x) / (1 - 2 * matte.value.y) : 1),
)
const inset = computed(() =>
  matte.value ? 'inset(' + matte.value.y * 100 + '% ' + matte.value.x * 100 + '%)' : 'none',
)
function loaded() {
  width.value = video.value.videoWidth
  height.value = video.value.videoHeight
  if (studio.seek?.id === studio.clip) goTo(studio.seek.time)
  else if (v.value?.span?.[0]) jump(v.value.span[0])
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
async function extract(auto = false) {
  error.value = msg.value = ''
  const [x, y, a, b] = roi.value || [0, 0, 1, 1]
  if (a - x < 0.04 || b - y < 0.04) {
    error.value = '请重新框选清晰的操作区域。'
    return
  }
  try {
    await submit({ job: 'extract', id: studio.clip, roi: auto ? null : roi.value })
    editing.value = false
  } catch (e) {
    error.value = e.message
  }
}
</script>
<template>
  <div id="input-video" class="video-workspace">
    <div v-if="!tracking" class="result-strip" aria-label="视频库统计">
      <div v-for="stat in metrics" :key="stat.name">
        <div class="stat-name">
          {{ stat.name }}<span v-if="stat.percent != null">{{ fmt(stat.percent, 1) }}%</span>
        </div>
        <strong>{{ stat.value }}</strong> <span class="unit">{{ stat.unit }}</span>
        <div v-if="stat.percent != null" class="meter">
          <i :style="{ width: stat.percent + '%' }"></i>
        </div>
      </div>
    </div>
    <p v-if="fetchError || error" class="error" role="alert">{{ fetchError || error }}</p>
    <p v-if="msg" class="notice" role="status">{{ msg }}</p>
    <div
      class="library-grid"
      :class="{ portrait: aspect < 1, short: visible.length <= 4, tracking }"
      :style="{ '--aspect': aspect }"
    >
      <section class="viewer dock">
        <div class="dock-title">
          <b>{{ selected ? '视频 ' + currentNumber : '视频预览' }}</b>
          <div v-if="selected" class="preview-actions">
            <button @click="motionLink" class="textbtn">手法识别</button>
            <a
              :href="url('video', { id: selected })"
              :download="currentNumber + '.mp4'"
              class="textbtn"
              :aria-label="'保存视频 ' + currentNumber"
              title="按视频编号保存 MP4"
              ><svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                stroke-width="1.3"
                aria-hidden="true"
              >
                <path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4" /></svg
            ></a>
          </div>
        </div>
        <div v-if="v" class="film">
          <div class="screen" :style="{ aspectRatio: aspect }">
            <video
              ref="video"
              :key="v.id"
              :preload="teaching ? 'metadata' : 'auto'"
              controls
              controlslist="nodownload"
              playsinline
              muted
              :src="url('video', { id: v.id })"
              @loadedmetadata="loaded"
              :style="{ objectViewBox: inset }"
              @loadeddata="readMatte"
              @seeked="readMatte"
              @play="play"
              @pause="cancel"
              @timeupdate="
                (event) => {
                  time = event.target.currentTime
                  readMatte()
                }
              "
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
                v-if="!editing && overlay && activeROI && (!teaching || v.tracking)"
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
        <div v-else class="no-video">{{ clips.length ? '读取视频…' : '无匹配视频' }}</div>
        <div v-if="v && tracking" class="controls">
          <label v-if="v.points.length" class="inline"
            ><input type="checkbox" v-model="overlay" />轨迹</label
          >
          <button v-if="v.span" @click="jump(v.span[0])">有效段</button>
          <button
            @click="
              () => {
                video.pause()
                editing = !editing
              }
            "
          >
            {{ editing ? '取消' : '工作区' }}
          </button>
          <button :disabled="!!studio.busy" @click="extract(!editing)">
            {{ editing ? '按框选区提取' : '提取轨迹' }}
          </button>
        </div>
      </section>
      <section class="directory dock" aria-label="视频索引">
        <div class="dock-title">
          <b>视频索引</b>
          <button class="textbtn" :disabled="!clips.length" @click="exportCatalog">
            <svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              stroke-width="1.3"
              aria-hidden="true"
            >
              <path d="M8 1v9m-4-4 4 4 4-4M2 10v4h12v-4" /></svg
            >导出 CSV
          </button>
        </div>
        <div class="catalog-controls">
          <label class="search"
            ><svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              stroke-width="1.4"
              aria-hidden="true"
            >
              <circle cx="6.4" cy="6.4" r="4.8" />
              <path d="m10 10 4.6 4.6" /></svg
            ><input type="search" v-model="query" placeholder="搜索视频编号" aria-label="搜索视频编号"
          /></label>
          <select v-if="teaching" v-model="source" aria-label="筛选目录">
            <option value="">全部目录</option>
            <option v-for="folder in folders" :key="folder" :value="folder">{{ folder }}</option>
          </select>
          <select v-model="screen" aria-label="结果筛选">
            <option value="">全部状态</option>
            <option value="complete">全部完成</option>
            <option v-for="[key, label] in modes" :key="key" :value="key">{{ label }}已完成</option>
          </select>
        </div>
        <div class="index-body">
          <table class="catalog-table">
            <thead>
              <tr>
                <th>视频编号</th>
                <th>时长</th>
                <th v-for="[k, label] in modes" :key="k">{{ label }}</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="r in visible"
                :key="r.id"
                :class="{ current: selected === r.id }"
                @click="studio.clip = r.id"
              >
                <td>
                  <button class="textbtn" :aria-current="selected === r.id || null">
                    {{ r.number }}
                  </button>
                </td>
                <td>{{ duration(r.end - r.start) }}</td>
                <td v-for="[k, label] in modes" :key="k">
                  <svg
                    v-if="has(r, k)"
                    role="img"
                    :aria-label="label + '已完成'"
                    class="ok"
                    viewBox="0 0 18 18"
                  >
                    <path
                      d="m2.5 9 4.2 4.3L15.6 4.7"
                      fill="none"
                      stroke="currentColor"
                      stroke-width="2.1"
                      stroke-linecap="round"
                      stroke-linejoin="round"
                    />
                  </svg>
                  <span v-else aria-label="暂无完成记录" class="na">—</span>
                </td>
              </tr>
            </tbody>
          </table>
          <div v-if="!clips.length" class="empty">
            没有匹配的视频　<button class="textbtn" @click="clearFilters">清除筛选</button>
          </div>
        </div>
        <div class="pager">
          <span>共 {{ clips.length }} {{ teaching ? '部' : '段' }}</span>
          <div v-if="pages > 1">
            <button aria-label="上一页" :disabled="page === 0" @click="page--">‹</button>
            <span>{{ page + 1 }} / {{ pages }}</span>
            <button aria-label="下一页" :disabled="page + 1 >= pages" @click="page++">›</button>
          </div>
        </div>
      </section>
      <SceneReading
        v-if="v && !tracking"
        :clip="v"
        :evidence="evidence"
        :time="time"
        @replay="replay"
      />
    </div>
    <template v-if="v">
      <section v-if="tracking" class="chapter" id="detect">
        <h3>工作点轨迹</h3>

        <div class="controls" v-if="evidence?.intervals.length > 1">
          <select v-model.number="spanIndex" aria-label="连续轨迹区间" @change="showAt(run.start)">
            <option v-for="(span, i) in evidence.intervals" :key="i" :value="i">
              {{ fmt(span.start) }}–{{ fmt(span.end) }} s
            </option>
          </select>
        </div>
        <Pane
          v-if="v.tracking?.measured.length"
          title="图像坐标的时序变化"
          :name="currentNumber + '-image-plane'"
          graphic
        >
          <Plate :panels="trackPanels" :columns="2" interactive @seek="(p) => showAt(p.x)" />
        </Pane>
        <p v-else class="notice">{{ evidence?.reason || '未获得连续工作点' }}</p>
        <Pane v-if="temporal" title="视频工作点的时空轨迹" graphic
          ><SpatialPlot
            :traces="temporal.traces"
            :index="mark?.index ?? 0"
            :axes="['u (px)', 'v (px)', 't (s)']"
            :scale="[1, 1, temporal.slope]"
        /></Pane>
      </section>
      <section v-if="tracking" class="chapter" id="decompose">
        <h3>动作基元</h3>
        <template v-if="v.profile">
          <Pane title="工作点的相对运动" :name="currentNumber + '-motion'" graphic>
            <Plate
              :panels="motionPanels"
              :legend="false"
              interactive
              @seek="(p) => showAt(profile[Math.min(profile.length - 1, p.index)][0])"
            />
          </Pane>
          <div class="tablebox">
            <table>
              <thead>
                <tr>
                  <th>时间 / s</th>
                  <th>观测点</th>
                  <th>相对推进速率</th>
                  <th>横向范围 / L</th>
                  <th>低速占比</th>
                  <th>模式</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="s in segments" :key="s.id">
                  <td>
                    <button class="textbtn" @click="replay(s)">
                      {{ fmt(s.start) }}–{{ fmt(s.end) }}
                    </button>
                  </td>
                  <td>{{ s.count }}</td>
                  <td>{{ fmt(s.features.advance, 3) }}</td>
                  <td>{{ fmt(s.features.lateral, 4) }}</td>
                  <td>{{ fmt(s.features.slow * 100, 1) }}%</td>
                  <td>{{ s.pattern || (s.eligible ? '单段观测' : '仅观测') }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </template>
        <p v-else>{{ evidence?.reason || '无连续位移记录' }}</p>
      </section>
    </template>
  </div>
</template>
<style scoped>
#input-video {
  scroll-margin-top: 72px;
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

.preview-actions {
  display: flex;
  gap: 13px;
  align-items: center;
}
.video-workspace {
  container-type: inline-size;
}
.library-grid {
  --film-h: clamp(440px, calc(100dvh - 320px), 625px);
  display: grid;
  grid-template-columns: minmax(0, 0.98fr) minmax(440px, 1.02fr);
  gap: 16px;
  align-items: start;
}
.library-grid.portrait {
  grid-template-columns: clamp(278px, calc(var(--film-h) * var(--aspect) + 28px), 45%) minmax(0, 1fr);
}
.viewer .film {
  padding: 12px;
  display: grid;
  place-items: center;
  background: white;
}
.screen {
  position: relative;
  width: min(100%, calc(var(--film-h) * var(--aspect)));
  max-height: var(--film-h);
}
.screen video {
  object-fit: contain;
}
.no-video,
.empty {
  display: grid;
  place-content: center;
  text-align: center;
  color: var(--muted);
  min-height: 130px;
}
.viewer .controls {
  margin: 8px 12px;
}
.directory {
  min-width: 0;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.catalog-controls {
  display: flex;
  gap: 10px;
  padding: 12px 16px;
  align-items: center;
}
.catalog-controls select {
  flex: 1;
  max-width: 35%;
  text-overflow: ellipsis;
}
.catalog-controls select:last-child {
  max-width: 155px;
}
.search {
  position: relative;
  flex: 1.2;
  min-width: 0;
}
.search svg {
  position: absolute;
  left: 10px;
  top: calc(50% - 8px);
  color: var(--muted);
}
.search input {
  padding-left: 32px;
  width: 100%;
}
.pager,
.pager div {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
}
.pager {
  padding: 8px 16px;
  border-top: 1px solid var(--line);
  min-height: 48px;
  color: var(--muted);
  font-size: 14px;
}
.pager button {
  font: 22px/1 Arial;
  width: 30px;
  height: 30px;
  padding: 0 0 3px;
}
.catalog-table {
  font-size: 15px;
  line-height: 1.25;
}
.catalog-table :is(th, td) {
  padding: 0 8px;
  text-align: center;
  height: clamp(34px, calc((var(--film-h) - 118px) / 10), 51px);
  width: 16%;
}
.catalog-table th {
  height: 36px;
  font-size: 14px;
  border-block: 1px solid var(--line);
}
.catalog-table :is(th, td):first-child {
  text-align: left;
  padding-left: 18px;
  width: 36%;
}
.catalog-table tbody tr {
  cursor: pointer;
}
.catalog-table tr.current td {
  color: #00599e;
  background: #e2f1ff;
}
.catalog-table tr.current td:first-child {
  box-shadow: inset 3px 0 var(--blue);
}
.catalog-table button {
  font:
    500 15px/1.3 Consolas,
    monospace;
  padding: 4px 0;
  color: var(--ink);
}
.catalog-table tr.current button {
  color: #00599e;
  font-weight: 700;
}
.ok {
  display: block;
  width: 16px;
  height: 16px;
  margin: auto;
  color: #008365;
}
.na {
  color: #8294a3;
}
.index-body {
  overflow: auto;
  flex: 1;
}
.scene {
  grid-column: 1/-1;
}
@container (min-width:841px) {
  .library-grid:not(.portrait):not(.short) .directory {
    grid-column: 2;
    grid-row: 1/3;
  }
  .library-grid:not(.portrait):not(.short) .scene {
    grid-column: 1;
    grid-row: 2;
    --row-limit: clamp(145px, calc(var(--film-h) - 46cqw / var(--aspect) - 80px), 320px);
  }
}
@container (min-width:711px) {
  .library-grid.short .viewer {
    grid-row: 1/3;
  }
  .library-grid.short .scene {
    grid-column: 2;
    grid-row: 2;
    --row-limit: clamp(150px, calc(var(--film-h) - 260px), 340px);
  }
  .library-grid.short,
  .library-grid:not(.portrait) {
    grid-template-rows: auto 1fr;
  }
}
@container (max-width:840px) {
  .library-grid:not(.portrait) {
    grid-template-columns: minmax(0, 1fr);
    grid-template-rows: auto;
  }
  .library-grid:not(.portrait).short .viewer,
  .library-grid:not(.portrait).short .scene {
    grid-column: 1;
    grid-row: auto;
  }
  .catalog-controls {
    flex-wrap: wrap;
    gap: 6px;
    padding: 10px;
  }
  .catalog-controls select {
    max-width: 31%;
  }
}
@container (max-width:710px) {
  .library-grid.portrait {
    grid-template-columns: 1fr;
  }
  .viewer .film {
    padding: 8px;
  }
  .catalog-table :is(th, td) {
    padding-inline: 4px;
  }
  .catalog-table :is(th, td):first-child {
    padding-left: 10px;
  }
}
@container (max-width:480px) {
  .catalog-controls .search {
    flex-basis: 100%;
  }
  .catalog-controls select {
    max-width: 100%;
  }
}
</style>
