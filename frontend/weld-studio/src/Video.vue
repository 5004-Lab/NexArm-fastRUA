<script setup>
import { computed, ref, watch, onBeforeUnmount } from 'vue'
import { studio, useRecord, request, submit, recent, quality, fmt, url } from './research.js'
import SceneReading from './SceneReading.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'
import Pane from './Pane.vue'

import SpatialPlot from './SpatialPlot.vue'
const props = defineProps({ tracking: Boolean })
const activeTime = ref(0)

const ov = computed(() => studio.overview)
const teaching = computed(() => ov.value.clips.find((c) => c.id === studio.clip)?.dataset === 'teaching')
const catalog = computed(() => {
  const analyzed = new Map((studio.report?.clips || []).map((c) => [c.id, c]))
  return ov.value.clips
    .filter((c) => (c.dataset === 'teaching') === teaching.value)
    .map((c) => {
      const result = analyzed.get(c.id)
      return result ? { ...c, quality: result.segments.length ? 'tracked' : 'untracked' } : c
    })
})
const complete = computed(() => new Set(studio.jobs.scenes?.video?.done || []))
const filterLabels = Object.fromEntries(Object.entries(quality).filter(([key]) => key !== 'pending'))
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
  const words = query.value.trim().toLowerCase().split(/\s+/)
  return catalog.value.filter(
    (r) =>
      (!screen.value ||
        (screen.value === 'scenes'
          ? complete.value.has(r.id)
          : screen.value === 'waiting'
            ? !complete.value.has(r.id)
            : r.quality === screen.value)) &&
      (!source.value || (teaching.value ? r.folder === source.value : r.source_id === source.value)) &&
      (!teaching.value || words.every((w) => (r.folder + ' ' + r.title).toLowerCase().includes(w))),
  )
})
const folders = computed(() => {
  const counts = new Map()
  for (const r of catalog.value) counts.set(r.folder, (counts.get(r.folder) || 0) + 1)
  return [...counts]
})
function clearFilters() {
  query.value = screen.value = source.value = ''
}
const duration = (t) => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0')
const selected = computed(() => (clips.value.some((c) => c.id === studio.clip) ? studio.clip : ''))
const sources = computed(() =>
  Array.from(new Map(catalog.value.map((r) => [r.source_id, r.title])).entries()),
)
const {
  data: raw,
  error: fetchError,
  reload,
} = useRecord('clip', () => (selected.value ? { id: selected.value } : null))
const evidence = computed(() => studio.report?.clips.find((c) => c.id === studio.clip))
const currentScene = ref(null)
const sceneWindows = computed(() =>
  currentScene.value?.id === studio.clip && currentScene.value.windows.length
    ? currentScene.value.windows
    : evidence.value?.windows,
)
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
const { data: segmentation, error: detError } = useRecord('detection', () =>
  v.value && props.tracking
    ? { id: v.value.id, time: activeTime.value, run: studio.report?.id || '' }
    : null,
)
let timer
watch(time, (n) => {
  if (stopTime != null && n >= stopTime) {
    stopTime = null
    video.value?.pause()
  }
  if (!video.value?.paused) {
    const s = evidence.value?.intervals.findIndex((span) => n >= span.start && n <= span.end)
    if (s >= 0) spanIndex.value = s
  }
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
const pageSize = 8
const pages = computed(() => Math.ceil(clips.value.length / pageSize))
const visible = computed(() => clips.value.slice(page.value * pageSize, (page.value + 1) * pageSize))
watch(
  [where, screen, source, query],
  () => {
    page.value = Math.max(0, Math.floor(where.value / pageSize))
  },
  { immediate: true },
)

function next(d) {
  const rows = clips.value
  studio.clip = rows[(where.value + d + rows.length) % rows.length].id
}
watch(raw, (data) => {
  stopTime = null
  const r = v.value
  cancel()
  clearTimeout(timer)
  time.value = 0
  activeTime.value = r?.span?.[0] || 0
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
  <div id="input-video">
    <div class="controls filters" :class="{ teaching }">
      <template v-if="teaching">
        <select aria-label="选择教学目录" v-model="source">
          <option value="">全部教学目录</option>
          <option v-for="[folder, n] in folders" :key="folder" :value="folder">
            {{ folder }} · {{ n }}
          </option>
        </select>
        <input v-model="query" type="search" aria-label="搜索教学视频" placeholder="搜索标题或目录" />
      </template>
      <select v-else aria-label="筛选视频来源" v-model="source">
        <option value="">全部来源</option>
        <option v-for="[k, t] in sources" :key="k" :value="k">{{ k }} · {{ t }}</option>
      </select>
      <select aria-label="筛选跟踪状态" v-model="screen">
        <option value="">全部状态</option>
        <option value="scenes">
          画面已解析 · {{ catalog.filter((r) => complete.has(r.id)).length }}
        </option>
        <option value="waiting">
          画面待解析 · {{ catalog.filter((r) => !complete.has(r.id)).length }}
        </option>
        <option v-for="(t, k) in filterLabels" :key="k" :value="k">
          {{ t }} · {{ catalog.filter((r) => r.quality === k).length }}
        </option>
      </select>
      <select v-if="!teaching" class="choose" aria-label="示范片段" v-model="studio.clip">
        <option v-for="c in clips" :value="c.id" :key="c.id">
          {{
            c.imported
              ? c.title
              : c.source_id +
                ' · ' +
                fmt(c.start, 1) +
                '–' +
                fmt(c.end, 1) +
                ' s · ' +
                c.process.split(' · 仅')[0]
          }}
        </option>
      </select>
      <div class="seg">
        <button @click="next(-1)" :disabled="!clips.length" aria-label="上一段">上一段</button
        ><button @click="next(1)" :disabled="!clips.length" aria-label="下一段">下一段</button>
      </div>
      <a
        v-if="selected"
        href="#recognition"
        class="btn"
        @click="
          () => {
            studio.motionId = selected
            studio.motionIndex = -1
          }
        "
        >运枪手法识别</a
      >
    </div>
  </div>
  <p v-if="!clips.length">
    此来源没有符合筛选条件的片段。<button class="textbtn" @click="clearFilters">清除筛选</button>
  </p>
  <p v-if="fetchError || error" class="error" role="alert">{{ fetchError || error }}</p>
  <p v-if="msg" class="notice" role="status">{{ msg }}</p>
  <template v-if="v">
    <h3 v-if="teaching" class="video-title">{{ v.title }}</h3>
    <div :class="{ observables: !tracking }">
      <Pane :title="'视频 ' + (where + 1) + ' / ' + clips.length">
        <template #tools>
          <label class="inline"><input type="checkbox" v-model="overlay" />轨迹</label>
          <button
            class="textbtn"
            @click="
              () => {
                video.pause()
                editing = !editing
              }
            "
          >
            {{ editing ? '结束框选' : '工作区' }}
          </button>
          <button v-if="v.span" class="textbtn" @click="jump(v.span[0])">有效段</button>
          <button :disabled="!!studio.busy" class="textbtn" @click="extract(!editing)">
            {{ editing ? '按框选区提取' : '提取轨迹' }}
          </button>
        </template>
        <div class="film">
          <div
            class="screen"
            :style="{
              aspectRatio: width > 1 ? width + '/' + height : '16/9',
              width: width > 1 ? 'min(100%,' + ((tracking ? 34 : 51) * width) / height + 'vh)' : '100%',
            }"
          >
            <video
              ref="video"
              :preload="teaching ? 'metadata' : 'auto'"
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
        <template #caption v-if="editing">拖选工作区后重新提取</template>
      </Pane>

      <SceneReading
        @results="currentScene = $event"
        v-if="!tracking"
        :clip="v"
        :evidence="evidence"
        :time="time"
        :teaching="teaching"
        @replay="replay"
      >
        <section class="directory" v-if="teaching" aria-label="教学视频列表">
          <div class="split">
            <h3>视频目录</h3>
            <div class="actions">
              <button class="textbtn" @click="page--" :disabled="!page">上一页</button>
              <span>{{ page + 1 }} / {{ pages }}</span>
              <button class="textbtn" @click="page++" :disabled="page + 1 >= pages">下一页</button>
            </div>
          </div>
          <button
            v-for="r in visible"
            :key="r.id"
            class="entry"
            :aria-current="r.id === v.id ? 'true' : null"
            :title="r.folder + ' / ' + r.title"
            @click="studio.clip = r.id"
          >
            <span>{{ r.title }}</span
            ><time>{{ duration(r.end) }}</time>
          </button>
        </section>
      </SceneReading>
    </div>
    <section v-if="!tracking" class="evidence-notes">
      <details v-if="sceneWindows?.length">
        <summary>时段观测明细</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>片段时间 / s</th>
                <th>原片时间 / s</th>
                <th>采样帧数</th>
                <th>人员可见性</th>
                <th>操作状态</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="w in sceneWindows" :key="w.id">
                <td>
                  <button class="textbtn" @click="replay(w)">{{ fmt(w.start) }}–{{ fmt(w.end) }}</button>
                </td>
                <td>{{ fmt(w.source_start) }}–{{ fmt(w.source_end) }}</td>
                <td>{{ w.samples.length }}</td>
                <td>{{ w.human || '—' }}</td>
                <td>{{ w.activity || '待复核' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
      <div
        v-if="v.caption || v.notes.revisions"
        class="explanation"
        :class="{ single: !v.notes.revisions || !v.caption }"
      >
        <div v-if="v.caption">
          <b>原始片段描述</b>
          <p>{{ v.caption }}</p>
        </div>
        <div v-if="v.notes.revisions">
          <b>专家讲解</b>
          <p v-for="n in v.notes.intervals" :key="n.revision">
            <button
              @click="
                () => {
                  showAt(n.start, true)
                }
              "
            >
              {{ fmt(n.start) }}–{{ fmt(n.end) }} s
            </button>
            {{ n.text }}　{{ n.reviewed ? '已复核' : '待复核' }}
          </p>
        </div>
      </div>
    </section>
    <section v-if="tracking" class="chapter" id="detect">
      <h3>工作点检测</h3>

      <div class="controls">
        <select
          v-if="evidence?.intervals.length > 1"
          v-model.number="spanIndex"
          aria-label="连续轨迹区间"
          @change="showAt(run.start)"
        >
          <option v-for="(span, i) in evidence.intervals" :key="i" :value="i">
            {{ fmt(span.start) }}–{{ fmt(span.end) }} s
          </option>
        </select>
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
        观测时刻 {{ fmt(segmentation.time, 3) }} s　峰值 {{ segmentation.peak }} / 255　候选
        {{ segmentation.components }} 个　{{ segmentation.point ? '有效观测' : '无可靠点' }}
      </p>
      <Pane
        v-if="v.tracking?.measured.length"
        title="图像坐标的时序变化"
        :name="v.id + '-image-plane'"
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
      <h3>动作基元分割</h3>
      <template v-if="v.profile">
        <Pane title="工作点的相对运动" :name="v.id + '-motion'" graphic>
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
                  <button class="textbtn" @click="replay(s)">{{ fmt(s.start) }}–{{ fmt(s.end) }}</button>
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
</template>
<style scoped>
#input-video {
  scroll-margin-top: 72px;
}
.observables {
  display: grid;
  grid-template-columns: minmax(0, 1.28fr) minmax(0, 1fr);
  gap: 0 24px;
  align-items: start;
}
.observables :deep(.figure) {
  margin: 0;
}
.observables :deep(.figurebar) {
  gap: 6px;
}
.observables :deep(.actions) {
  gap: 6px 10px;
}
.evidence-notes {
  margin-top: 20px;
}
@media (max-width: 1150px) {
  .observables {
    grid-template-columns: 1fr;
    gap: 16px;
  }
}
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
  max-width: 20%;
}
.filters .choose {
  max-width: 48%;
  flex: 1;
}
.filters.teaching select:first-child {
  max-width: 36%;
  flex: 1.5;
}
.filters.teaching input {
  flex: 1;
  min-width: 0;
}
.video-title {
  overflow-wrap: anywhere;
  margin: 12px 0;
}
.directory h3 {
  margin: 0;
}
.directory .split {
  min-height: 44px;
}
.directory .actions {
  display: flex;
  gap: 10px;
  align-items: center;
  font-variant-numeric: tabular-nums;
}
.directory .entry {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: center;
  text-align: left;
  gap: 12px;
  width: 100%;
  min-height: 44px;
  border: none;
  border-radius: 0;
  padding: 8px 12px;
}
.directory .entry span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.entry time {
  font-variant-numeric: tabular-nums;
  color: #45607a;
}
.directory .entry:nth-child(even) {
  background: #f6f8fa;
}
.directory .entry:hover,
.directory .entry[aria-current] {
  background: #e5f1fa;
  color: #005fa3;
}
.film {
  background: #0d1924;
  border-radius: 0;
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
  .filters.teaching select:first-child,
  .filters.teaching input {
    max-width: 100%;
    grid-column: 1 / -1;
  }
  .filters {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
  }
  .filters select {
    width: 100%;
  }
  .filters .seg {
    justify-self: end;
  }
  .filters select,
  .filters .choose {
    max-width: 100%;
  }
  .filters .choose {
    min-width: 0;
  }
}
</style>
