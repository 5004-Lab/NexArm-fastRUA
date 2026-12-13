<script setup>
import { computed, ref, watch, onBeforeUnmount } from 'vue'
import { useRecord, studio, submit, recent, url, fmt, csv, downloadJson } from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'

const props = defineProps({ page: String, title: String })
const { data: index, error: listError, reload: refresh } = useRecord('motion', () => ({}))
const id = computed(() => studio.motionId)
const {
  data: video,
  error: recordError,
  reload,
  loading,
} = useRecord('motion', () => (id.value ? { id: id.value } : null))
const labels = computed(() => index.value?.labels || {})
const rows = computed(
  () =>
    index.value?.clips.flatMap((c) =>
      c.segments.map((s, i) => ({ ...s, id: c.id, title: c.title, i })),
    ) || [],
)
const counts = computed(() =>
  Object.fromEntries(
    Object.keys(labels.value).map((k) => [k, rows.value.filter((s) => s.label === k).length]),
  ),
)
const target = (label) => ['straight', 'zigzag', 'crescent', 'triangle'].includes(label)
const comparison = computed(() => {
  const recorded = rows.value.filter((s) => s.baseline)
  const n = recorded.length
  if (!n) return null
  const before = recorded.filter((s) => target(s.baseline.label)).length
  const after = recorded.filter((s) => target(s.label)).length
  const kept = recorded.filter((s) => target(s.label) && s.label === s.baseline.label).length
  const added = recorded.filter((s) => target(s.label) && !target(s.baseline.label)).length
  return { n, before, after, kept, added }
})
const rank = (s) =>
  (target(s.label) ? 100 : 0) +
  (s.reason.includes('一致') && !s.reason.includes('不一致') ? 25 : 0) +
  (s.timing?.marks?.length ? -15 : 0) +
  s.end -
  s.start
const best = (arr) => arr.slice().sort((a, b) => rank(b) - rank(a))[0]
const catalog = computed(
  () =>
    index.value?.clips
      .slice()
      .sort((a, b) => a.title.localeCompare(b.title, 'zh-CN', { numeric: true })) || [],
)
const raw = computed(() => studio.overview.clips.find((c) => c.id === id.value))
const part = computed(() => video.value?.segments[studio.motionIndex])
let keepStart = null
watch(video, (record) => {
  if (!record?.segments.length) return
  const match = record.segments.findIndex(
    (p) => keepStart != null && p.start <= keepStart && keepStart <= p.end,
  )
  if (match >= 0) studio.motionIndex = match
  else if (!record.segments[studio.motionIndex] || keepStart != null) {
    const preferred = best(record.segments)
    studio.motionIndex = record.segments.indexOf(preferred)
  }
  keepStart = null
})
const busy = computed(() => (studio.busy?.job === 'recognize' ? studio.busy : null))
const err = ref(''),
  pending = ref(false)
const player = ref(),
  clock = ref(0),
  playing = ref(false),
  show = ref(true),
  speed = ref(1),
  overlayMode = ref('local')
const stamp = (s) => fmt(s.start, 2) + ' – ' + fmt(s.end, 2) + ' s'
const summary = [
  ['advance', '平均推进速度', 'px/s'],
  ['amplitude', '摆动半幅中位数', 'px'],
  ['frequency', '摆动频率中位数', 'Hz'],
  ['dwell', '累计停留时间', 's'],
]
function choose(item) {
  if (!item) return
  studio.motionIndex = item.i ?? 0
  studio.motionId = item.id
  studio.clip = item.id
  err.value = ''
}
function chooseClip(uid) {
  choose(best(rows.value.filter((s) => s.id === uid)) || { id: uid })
}
watch(index, (x) => {
  if (!x) return
  if (!id.value)
    choose(best(rows.value) || x.clips[0] || studio.overview.clips.find((c) => c.dataset === 'teaching'))
})
watch(recent, (j) => {
  if (j?.job !== 'recognize' || j.status !== 'complete') return
  refresh()
  if (j.source === id.value) {
    keepStart = part.value?.start ?? -1
    reload()
  }
})
async function recognize() {
  if (pending.value || studio.busy) return
  err.value = ''
  pending.value = true
  try {
    await submit({ job: 'recognize', id: id.value })
  } catch (e) {
    err.value = e.message
  } finally {
    pending.value = false
  }
}
const original = computed(() => (raw.value?.dataset === 'teaching' ? 'teaching' : 'experience'))
function library(t) {
  studio.clip = id.value
  studio.seek = { id: id.value, time: t }
  location.hash = original.value
}
const at = (rows, t) => rows.reduce((a, p) => (Math.abs(p[0] - t) < Math.abs(a[0] - t) ? p : a))
const observed = computed(() =>
  part.value?.observed.length ? at(part.value.observed, clock.value) : null,
)
const trace = computed(() => (part.value?.trace.length ? at(part.value.trace, clock.value) : null))
const clamp = (t) => (part.value ? Math.max(part.value.start, Math.min(part.value.end, t)) : t)
let frame
function pause() {
  cancelAnimationFrame(frame)
  playing.value = false
  player.value?.pause()
}
function seek(t) {
  if (!Number.isFinite(t)) return
  clock.value = clamp(t)
  if (player.value?.readyState) player.value.currentTime = clock.value
}
function sync() {
  const el = player.value
  if (!el || !playing.value) return
  if (part.value && el.currentTime >= part.value.end) {
    pause()
    seek(part.value.end)
    return
  }
  if (Math.abs(el.currentTime - clock.value) > 0.036) clock.value = el.currentTime
  frame = requestAnimationFrame(sync)
}
function toggle() {
  if (playing.value) {
    pause()
    return
  }
  if (!player.value) return
  if (part.value && (clock.value >= part.value.end - 0.035 || clock.value < part.value.start))
    seek(part.value.start)
  player.value.playbackRate = speed.value
  player.value.play().catch((e) => {
    if (e.name !== 'AbortError') err.value = e.message
  })
}
function ready() {
  player.value.playbackRate = speed.value
  seek(part.value?.start || 0)
}
watch(part, (s) => {
  pause()
  if (overlayMode.value === 'phase' && !s?.evidence?.triangle) overlayMode.value = 'local'
  if (s) seek(s.start)
})
watch(speed, (v) => {
  if (player.value) player.value.playbackRate = v
})
onBeforeUnmount(pause)
const ink = '#d95319'
const loop = computed(() => part.value?.evidence?.triangle)
const advance = computed(() => part.value?.evidence?.advance_segment)
const advanceSamples = computed(() =>
  advance.value
    ? part.value.trace.filter(
        (p) => p[0] >= advance.value.start - 0.0001 && p[0] <= advance.value.end + 0.0001,
      )
    : [],
)
const phasePlate = computed(() => {
  const tri = loop.value
  if (!tri) return []
  const path = tri.phase_xy.map(([x, y]) => [x, -y])
  const vertices = tri.corners.map((i) => path[i])
  return [
    {
      xlabel: '相对水平位移 / px',
      ylabel: '相对纵向位移 (−y) / px',
      equal: true,
      lines: [
        series('周期中位轨迹', [...path, path[0]]),
        series('内接三角形', [...vertices, vertices[0]], 3, { dash: '6 4', width: 1.8 }),
        series('转角', vertices, 1, { onlyDots: true, r: 3.4 }),
      ],
    },
  ]
})
const line = computed(() => {
  if (!part.value?.trace.length) return []
  const { observed: pts, trace: t, turns, evidence: e } = part.value
  const global = overlayMode.value === 'image'
  const xy = (p) => [p[1], global ? -p[2] : p[2]]
  const paths = global
    ? [
        series('弧光中心', pts.map(xy), 0, { width: 1.6 }),
        ...(e.corrected
          ? [
              series(
                '背景校正',
                pts.map((p) => [p[3], -p[4]]),
                1,
              ),
            ]
          : []),
        ...(part.value.baseline_xy
          ? [series('旧版观测', part.value.baseline_xy.map(xy), 4, { dash: '5 4', width: 1.5 })]
          : []),
      ]
    : [
        series('运枪轨迹', t.map(xy)),
        ...(advanceSamples.value.length
          ? [series('判别区间', advanceSamples.value.map(xy), 1, { dash: '', width: 3.2 })]
          : []),
        ...(turns.length
          ? [
              series(
                '换向点',
                turns.map((z) => xy(at(t, z))),
                1,
                { onlyDots: true, r: 2.9 },
              ),
            ]
          : []),
      ]
  return [
    {
      xlabel: global ? '图像水平位置 / px' : '推进位移 / px',
      ylabel: global ? '图像纵向位置 (−y) / px' : '横向位移 / px',
      lines: paths,
      equal: true,
      marker: xy(global ? observed.value : trace.value),
      markerColor: ink,
    },
  ]
})
function traceSeek({ index: i, line: j }) {
  const s = part.value
  if (overlayMode.value === 'local' && advance.value && j === 1) return seek(advanceSamples.value[i][0])
  if (overlayMode.value === 'image' && s.baseline_xy && j === (s.evidence.corrected ? 2 : 1))
    return seek(s.baseline_xy[i][0])
  seek(overlayMode.value === 'image' ? s.observed[i][0] : j === 1 ? s.turns[i] : s.trace[i][0])
}
const features = computed(() => {
  const s = part.value
  if (!s) return []
  const timing = s.cycles.map(([a, b, amp, f]) => [(a + b) / 2, amp, f])
  return [
    ['推进速度', 'px/s', s.trace.map((r) => [r[0], r[3]])],
    ['摆动半幅', 'px', timing.map((r) => [r[0], r[1]])],
    ['摆动频率', 'Hz', timing.map((r) => [r[0], r[2]])],
    ['单次停留时长', 's', s.trace.map((r) => [r[0], r[4]])],
  ].map(([title, ylabel, data], i) => ({
    title,
    ylabel,
    xlabel: '原片时间 / s',
    domain: [s.start, s.end],
    limits: i === 3 && !s.stops.length ? [0, 0.25] : i > 0 ? [0, undefined] : undefined,
    lines: [series(title, data, i, { dash: '', dots: i === 1 || i === 2, r: 2.7 })],
    marks: [clock.value],
    empty: data.length ? null : '未检测到稳定周期',
  }))
})
const signals = computed(() => {
  if (!part.value) return []
  const s = part.value
  return ['推进位移', '横向位移'].map((title, i) => ({
    title,
    xlabel: '原片时间 / s',
    ylabel: 'px',
    marks: [clock.value],
    lines: [
      series(
        title,
        s.trace.map((p) => [p[0], p[i + 1]]),
        0,
      ),
      ...(i && s.turns.length
        ? [
            series(
              '换向点',
              s.turns.map((t) => [t, at(s.trace, t)[2]]),
              1,
              { onlyDots: true },
            ),
          ]
        : []),
    ],
  }))
})
const color = {
  straight: '#0072bd',
  zigzag: '#007866',
  crescent: '#a34313',
  triangle: '#77478d',
  other: '#43614d',
  inactive: '#6e6259',
  unknown: '#5e7080',
}
const filter = ref('')
const filtered = computed(() =>
  rows.value.filter((s) =>
    filter.value === 'new'
      ? s.baseline && target(s.label) && !target(s.baseline.label)
      : !filter.value || s.label === filter.value,
  ),
)
function selectGroup(key) {
  filter.value = key
  choose(best(filtered.value))
}
const ledger = ref()
function locationToLedger() {
  selectGroup('new')
  if (props.page === 'techniques') ledger.value?.scrollIntoView({ block: 'center' })
  else {
    const stop = watch(
      ledger,
      (el) => {
        if (el) {
          stop()
          requestAnimationFrame(() => el.scrollIntoView({ block: 'center' }))
        }
      },
      { flush: 'post' },
    )
    location.hash = 'techniques'
  }
}
function inspect(s) {
  choose(s)
  player.value?.scrollIntoView({ block: 'center' })
}
function downloadComparison() {
  csv('motion-comparison', [
    [
      'id',
      'window',
      'start_s',
      'end_s',
      'baseline',
      'label',
      'baseline_reason',
      'reason',
      'local_start_s',
      'local_end_s',
    ],
    ...rows.value.map((s) => [
      s.id,
      s.i + 1,
      s.start,
      s.end,
      s.baseline?.label,
      s.label,
      s.baseline?.reason,
      s.reason,
      s.support_interval?.[0],
      s.support_interval?.[1],
    ]),
  ])
}
const sourceTime = computed(() => (part.value ? stamp(part.value) : ''))
const rateMarks = computed(() =>
  [...new Set((part.value?.timing?.marks || []).map((m) => m.text))].join('、'),
)
const strokes = computed(() => {
  const { turns, trace } = part.value
  if (turns.length < 2) return []
  const paths = turns
    .slice(1)
    .map((end, i) => {
      const q = trace.filter((p) => p[0] >= turns[i] && p[0] <= end)
      const [, s0, d0] = q[0],
        [, s1, d1] = q.at(-1)
      const excursion = d1 - d0
      if (Math.abs(excursion) < 0.001) return null
      return series(
        '',
        q.map(([, s, d]) => {
          const x = (d - d0) / excursion
          return [x, (s - s0 - x * (s1 - s0)) / Math.abs(excursion)]
        }),
        i % 2,
        { width: 1.8 },
      )
    })
    .filter(Boolean)
  return [
    {
      title: '逐次摆动的弯曲程度',
      xlabel: '横向行程比例',
      ylabel: '相对弓高',
      lines: [
        series(
          '直线基准',
          [
            [0, 0],
            [1, 0],
          ],
          4,
          { dash: '6 5' },
        ),
        ...paths,
      ],
    },
  ]
})
const evidence = computed(() => part.value?.evidence)
const clipName = computed(() => id.value + '-' + (studio.motionIndex + 1))
function downloadTrace() {
  const s = part.value
  csv(clipName.value, [
    [
      'id',
      'label',
      'video_time_s',
      'speed_notice',
      's_px',
      'd_px',
      'advance_px_s',
      'amplitude_px',
      'frequency_hz',
      'dwell_elapsed_s',
    ],
    ...s.trace.map(([t, a, b, v, h]) => {
      const candidates = s.cycles.filter(([x, y]) => x <= t && t <= y)
      const p = candidates.sort(
        (x, y) => Math.abs(x[0] + x[1] - 2 * t) - Math.abs(y[0] + y[1] - 2 * t),
      )[0]
      return [id.value, s.label, t, rateMarks.value, a, b, v, p?.[2], p?.[3], h]
    }),
  ])
}
</script>
<template>
  <p v-if="listError || recordError || err" class="error" role="alert">
    {{ listError || recordError || err }}
  </p>
  <p v-if="!index && !listError" role="status">正在读取运枪分析记录…</p>
  <section class="motion" v-if="index">
    <div class="split cohort">
      <strong>{{ catalog.length }} 部视频　{{ rows.length }} 个观测片段</strong>
      <div class="seg" aria-label="手法样本">
        <button
          v-for="(label, key) in labels"
          :key="key"
          :disabled="!counts[key]"
          :aria-pressed="part?.label === key"
          @click="selectGroup(key)"
        >
          {{ label }} · {{ counts[key] }}
        </button>
      </div>
    </div>
    <div v-if="comparison" class="split audit">
      <span
        >四类手法候选覆盖　上版 {{ comparison.before }} / {{ comparison.n }}　<strong
          >本版 {{ comparison.after }} / {{ comparison.n }}</strong
        >　同类保留 {{ comparison.kept }} 段</span
      >
      <div class="actions">
        <button v-if="comparison.added" class="textbtn" @click="locationToLedger">
          新增 {{ comparison.added }} 段
        </button>
        <button class="textbtn" @click="downloadComparison">逐段对照 CSV</button>
      </div>
    </div>
    <div v-if="id" class="controls files">
      <select :value="id" aria-label="分析原片" @change="chooseClip($event.target.value)">
        <option v-if="!catalog.some((c) => c.id === id)" :value="id">{{ raw?.title || id }}</option>
        <option v-for="c in catalog" :key="c.id" :value="c.id">{{ c.title }}</option>
      </select>
      <select v-if="part" aria-label="操作片段" v-model.number="studio.motionIndex">
        <option v-for="(s, i) in video.segments" :value="i" :key="i">
          {{ i + 1 }} · {{ stamp(s) }} · {{ labels[s.label] }}
        </option>
      </select>
      <button
        v-if="!loading"
        :class="{ primary: !video }"
        :disabled="!!studio.busy || pending"
        @click="recognize"
      >
        {{ video ? '重新识别' : '开始识别' }}
      </button>
      <button class="textbtn" @click="library(part?.start || 0)">查看原片</button>
    </div>
    <div v-if="busy" role="status" class="notice">
      {{
        busy.stage === 'timing'
          ? '识别剪辑倍速'
          : busy.stage === 'refine'
            ? '弧光重定位及镜头运动校正'
            : busy.stage === 'classify'
              ? '匹配运动模式'
              : busy.stage === 'track'
                ? '定位弧光中心'
                : '读取视频'
      }}
      <progress v-if="busy.total" :value="busy.step" :max="busy.total"></progress>
      {{ busy.step || 0 }} / {{ busy.total || '—' }} s
    </div>
    <p v-if="loading" role="status">载入时间序列…</p>
    <p v-else-if="!video && !busy && !recordError">
      可在<a href="#teaching">教学视频库</a>选择原片，再启动自动识别。
    </p>
    <p v-else-if="video && !part" class="notice">
      已观测 {{ video.detected }} 帧，未找到足够连续的运动片段。
    </p>
    <template v-if="video && part">
      <div class="focus">
        <div class="sourcefilm">
          <div class="split sub">
            <b>原片回放</b
            ><label v-if="observed"><input type="checkbox" v-model="show" /> 叠加轨迹</label>
          </div>
          <div class="screen" :style="{ '--ratio': video.size[0] / video.size[1] }">
            <div class="frame">
              <video
                ref="player"
                :key="id"
                muted
                playsinline
                preload="auto"
                :src="url('video', { id })"
                @loadedmetadata="ready"
                @error="err = '原片无法播放，请检查视频文件或浏览器解码支持'"
                @play="
                  () => {
                    playing = true
                    sync()
                  }
                "
                @pause="playing = false"
                @click="toggle"
              ></video>
              <svg
                v-if="show && observed"
                aria-hidden="true"
                :viewBox="'0 0 ' + video.size.join(' ')"
                preserveAspectRatio="none"
              >
                <polyline
                  :points="
                    part.observed
                      .filter((p) => p[0] <= clock + 0.002)
                      .map((p) => p[1] + ',' + p[2])
                      .join(' ')
                  "
                  fill="none"
                  stroke="#00f3d1"
                  stroke-width="2.4"
                  stroke-linejoin="round"
                />
                <circle
                  :cx="observed[1]"
                  :cy="observed[2]"
                  r="10"
                  fill="none"
                  stroke="#1b2333"
                  stroke-width="5"
                />
                <circle
                  :cx="observed[1]"
                  :cy="observed[2]"
                  r="10"
                  fill="none"
                  stroke="#ffba46"
                  stroke-width="2.8"
                />
              </svg>
            </div>
          </div>
          <div class="transport">
            <button class="primary" @click="toggle">{{ playing ? '暂停' : '播放' }}</button>
            <input
              type="range"
              aria-label="原片时间"
              :min="part.start"
              :max="part.end"
              step=".01"
              :value="clock"
              @input="seek(+$event.target.value)"
            />
            <output>{{ fmt(clock, 2) }} s</output>
            <select v-model.number="speed" aria-label="回放倍速">
              <option v-for="v in [0.25, 0.5, 1, 1.5, 2]" :value="v" :key="v">{{ v }}×</option>
            </select>
          </div>
        </div>
        <div class="plot">
          <div class="split sub">
            <b>{{ overlayMode === 'phase' ? '三角运条周期形态' : '二维运动轨迹' }}</b>
            <div class="seg" v-if="trace">
              <button :aria-pressed="overlayMode === 'local'" @click="overlayMode = 'local'">
                局部坐标
              </button>
              <button :aria-pressed="overlayMode === 'image'" @click="overlayMode = 'image'">
                图像坐标
              </button>
              <button v-if="loop" :aria-pressed="overlayMode === 'phase'" @click="overlayMode = 'phase'">
                周期折叠
              </button>
            </div>
          </div>
          <Plate
            v-if="overlayMode === 'phase' && loop"
            :panels="phasePlate"
            label="三角运条周期中位轨迹及转角"
          />
          <Plate
            v-else-if="trace"
            :panels="line"
            interactive
            @seek="traceSeek"
            label="弧光中心运动轨迹"
          />
          <div class="outcome">
            <strong :style="{ color: color[part.label] }"
              >{{ labels[part.label] }}{{ target(part.label) ? '候选' : '' }}</strong
            >
            <span>{{ part.reason }}</span>
          </div>
          <p v-if="loop" class="reading">
            <b>主周期 {{ fmt(loop.period) }} s</b> 环绕一致性 {{ fmt(loop.circulation, 3) }}　面积比
            {{ fmt(loop.fill, 3) }}
          </p>
          <p v-if="advance" class="reading">
            <button class="textbtn" @click="seek(advance.start)">判别区间 {{ stamp(advance) }}</button
            ><span
              >占本段 {{ fmt(100 * advance.fraction, 1) }}%　推进拟合位移
              {{ fmt(advance.travel_px, 1) }} px</span
            >
          </p>
          <p v-if="part.baseline" class="reading">
            <b>上版 · {{ labels[part.baseline.label] }}</b
            ><span>{{ part.baseline.reason }}</span>
          </p>
          <div class="reading" v-if="part.cue">
            <button class="textbtn" @click="library(part.cue.start)">
              {{ part.cue.source === 'captions' ? '字幕' : '原声' }} · {{ fmt(part.cue.start, 1) }} s
            </button>
            <span
              >{{ part.cue.text
              }}{{
                part.cue.continuous_shot
                  ? '（同镜头前段）'
                  : part.cue.stroke_aligned
                    ? '（按摆动时段匹配）'
                    : ''
              }}</span
            >
          </div>
          <div class="reading" v-else-if="part.view">
            <b>画面</b><span>{{ part.view.action }}</span>
          </div>
        </div>
      </div>
      <p class="speed-note" v-if="rateMarks">
        画面标注「{{ rateMarks }}」。速度、频率和停留时长均按视频时间计算。
      </p>
      <dl class="numbers" v-if="trace">
        <div v-for="[key, label, unit] in summary" :key="key">
          <dt>{{ label }}</dt>
          <dd>
            {{ fmt(part.features[key]) }} <span v-if="part.features[key] != null">{{ unit }}</span>
          </dd>
        </div>
      </dl>
      <div class="split meta">
        <span
          >{{ evidence.observations }} 帧 · {{ video.size.join(' × ') }} px ·
          {{ trace ? (evidence.corrected ? '已校正镜头运动' : '图像平面观测') : '未生成有效轨迹' }} ·
          视频时间</span
        >
        <div class="actions">
          <button v-if="trace" class="textbtn" @click="downloadTrace">片段 CSV</button>
          <button class="textbtn" @click="downloadJson(id, video)">原片 JSON</button>
        </div>
      </div>

      <template v-if="page === 'recognition'">
        <h3>整部视频的运动片段</h3>
        <div class="timeline" aria-label="操作片段时间轴">
          <button
            v-for="(s, i) in video.segments"
            :key="i"
            :aria-label="stamp(s) + labels[s.label]"
            :title="stamp(s) + ' · ' + labels[s.label]"
            :style="{
              left: (100 * s.start) / video.seconds + '%',
              width: (100 * (s.end - s.start)) / video.seconds + '%',
              background: color[s.label],
            }"
            :class="{ active: studio.motionIndex === i }"
            @click="studio.motionIndex = i"
          ></button>
        </div>
        <div class="split meta">
          <span>0 s</span><span>{{ sourceTime }}</span
          ><span>{{ fmt(video.seconds, 1) }} s</span>
        </div>
        <p v-if="part.view && !evidence.scene_disagreement && trace" class="reading">
          <button class="textbtn" @click="library(part.view.start)">
            画面解读 · {{ fmt(part.view.start, 1) }} s</button
          ><span>{{ part.view.text }}</span>
        </p>
      </template>

      <p v-if="evidence.scene_disagreement" class="speed-note">
        场景模型与运动观测不一致。场景标签为「{{ part.view.activity }}」。
      </p>
      <template v-if="page === 'trajectory' && trace">
        <Pane title="局部坐标分解" graphic :name="clipName + '-position'"
          ><Plate :panels="signals" :columns="2" interactive @seek="seek($event.x)"
        /></Pane>
        <p>
          背景匹配覆盖率 {{ fmt(100 * evidence.support, 1) }}%　轨迹噪声估计
          {{ fmt(evidence.noise) }} px　<span v-if="loop">主周期 {{ fmt(loop.period) }} s</span
          ><span v-else>有效换向 {{ part.turns.length }} 次</span>
        </p>
      </template>

      <template v-if="page === 'techniques'">
        <h3>手法判别依据</h3>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>轨迹形态</th>
                <template v-if="loop"
                  ><th>周期相关系数</th>
                  <th>环绕一致性</th>
                  <th>三角形面积比</th></template
                >
                <template v-else-if="advance"
                  ><th>稳定区间 / s</th>
                  <th>推进相关系数</th>
                  <th>横向误差 P90 / px</th></template
                >
                <template v-else
                  ><th>换向点</th>
                  <th>周期变异系数</th>
                  <th>相对弓高</th></template
                >
                <th>讲解线索</th>
                <th>融合结果</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>{{ advance ? '局部直线推进' : labels[evidence.shape] }}</td>
                <template v-if="loop"
                  ><td>{{ fmt(loop.correlation, 3) }}</td>
                  <td>{{ fmt(loop.circulation, 3) }}</td>
                  <td>{{ fmt(loop.fill, 3) }}</td></template
                >
                <template v-else-if="advance"
                  ><td>{{ fmt(advance.start) }} – {{ fmt(advance.end) }}</td>
                  <td>{{ fmt(advance.trend, 3) }}</td>
                  <td>{{ fmt(advance.lateral_p90_px) }}</td></template
                >
                <template v-else
                  ><td>{{ part.turns.length }}</td>
                  <td>{{ fmt(evidence.period_cv, 3) }}</td>
                  <td>{{ fmt(evidence.bow, 3) }}</td></template
                >
                <td>{{ labels[part.cue?.label] || (part.cue ? '其他或歧义' : '—') }}</td>
                <td>{{ labels[part.label] }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <Pane
          v-if="loop && overlayMode !== 'phase'"
          title="周期折叠及三角形拟合"
          graphic
          :name="clipName + '-triangle'"
        >
          <Plate :panels="phasePlate" />
        </Pane>
        <Pane
          v-else-if="strokes.length"
          title="换向点间的轨迹形态"
          graphic
          :name="clipName + '-strokes'"
        >
          <Plate :panels="strokes" :legend="false" />
        </Pane>
        <div class="split">
          <h3>小样本识别记录 · {{ filtered.length }} 段</h3>
          <select v-model="filter" aria-label="按识别结果筛选">
            <option value="">全部手法</option>
            <option v-if="comparison?.added" value="new">新增候选</option>
            <option v-for="(l, k) in labels" :key="k" :value="k">{{ l }}</option>
          </select>
        </div>
        <div ref="ledger" class="tablebox ledger">
          <table>
            <thead>
              <tr>
                <th>原片</th>
                <th>片段 / s</th>
                <th v-if="comparison">上版</th>
                <th>候选</th>
                <th>判别依据</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="s in filtered"
                :key="s.id + s.i"
                :class="{ selected: id === s.id && s.i === studio.motionIndex }"
              >
                <td>
                  <button class="textbtn" @click="inspect(s)" :title="s.title">
                    {{ s.title.slice(0, 19) }}
                  </button>
                </td>
                <td>{{ fmt(s.start, 1) }} – {{ fmt(s.end, 1) }}</td>
                <td v-if="comparison" :title="s.baseline?.reason">
                  {{ labels[s.baseline?.label] || '—' }}
                </td>
                <td :style="{ color: color[s.label] }">{{ labels[s.label] }}</td>
                <td>{{ s.reason }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
      <Pane v-if="trace" title="四项运动特征" graphic :name="clipName + '-features'">
        <Plate :panels="features" :legend="false" :columns="2" interactive @seek="seek($event.x)" />
      </Pane>
      <details v-if="trace">
        <summary>测量口径及事件记录</summary>
        <p v-if="loop">
          周期由二维运动的自相关峰估计。各周期按相位对齐，取中位轨迹后拟合最大内接三角形。面积比为三角形面积除以轨迹凸包面积，环绕一致性为有向扫掠面积之和的绝对值除以逐帧扫掠面积绝对值之和。摆动半幅取去趋势后一个周期内横向极差的一半，平均推进速度由相邻周期同相位位移估计。
        </p>
        <p v-else>
          速度取推进位移对原片时间的导数。相邻三个换向点构成一个滑动周期。半幅取两次横向行程的均值除以二，频率取周期倒数。未检出稳定周期时两项留空。
        </p>
        <p>
          以平面速度第 75 百分位的 20% 作为低速阈值，本段为
          {{ fmt(evidence.threshold) }} px/s。连续低速至少 0.20 s 记为候选停留。所有像素基于分析画幅。
        </p>
        <div class="tablebox" v-if="part.cycles.length">
          <table>
            <thead>
              <tr>
                <th>周期起止 / s</th>
                <th>半幅 / px</th>
                <th>频率 / Hz</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="c in part.cycles" :key="c[0]">
                <td>
                  <button class="textbtn" @click="seek(c[0])">{{ fmt(c[0]) }} – {{ fmt(c[1]) }}</button>
                </td>
                <td>{{ fmt(c[2]) }}</td>
                <td>{{ fmt(c[3]) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="controls">
          候选停留 · {{ part.stops.length }} 次
          <button v-for="s in part.stops" :key="s[0]" @click="seek(s[0])">
            {{ fmt(s[0]) }} – {{ fmt(s[1]) }} s
          </button>
        </div>
      </details>
    </template>
  </section>
</template>
<style scoped>
.speed-note {
  color: #8e4500;
  background: #fff5e5;
  padding: 8px 14px;
}
.cohort {
  background: var(--pale);
  padding: 12px 16px;
}
.audit {
  font-size: 16px;
  padding: 9px 0;
  color: #405770;
}
.audit strong {
  color: var(--navy);
}
.files select:first-child {
  flex: 1;
  min-width: min(260px, 100%);
  max-width: 100%;
}
.focus {
  display: grid;
  grid-template-columns: minmax(300px, 0.84fr) minmax(0, 1.16fr);
  gap: clamp(22px, 2vw, 42px);
  margin: 12px 0;
}
.sub {
  min-height: 42px;
  margin-bottom: 6px;
}
.sub button,
.transport button,
.transport select {
  padding: 4px 9px;
}
.screen {
  height: clamp(315px, 39vh, 445px);
  display: grid;
  place-items: center;
  background: #101925;
}
.frame {
  position: relative;
  aspect-ratio: var(--ratio);
  height: min(100%, calc(100cqw / var(--ratio)));
  max-width: 100%;
}
.screen {
  container-type: inline-size;
}
.frame video,
.frame svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
.frame svg {
  pointer-events: none;
}
.frame video {
  cursor: pointer;
}
.transport {
  display: flex;
  gap: 10px;
  align-items: center;
  margin-top: 12px;
}
.transport output {
  font: 16px Arial;
  font-variant-numeric: tabular-nums;
}
.outcome,
.reading {
  display: flex;
  gap: 12px;
  align-items: baseline;
  flex-wrap: wrap;
}
.reading span {
  flex: 1;
  min-width: 10em;
  overflow-wrap: anywhere;
}
.reading {
  color: #384f66;
  margin-top: 5px;
}
.outcome strong {
  font-size: 21px;
}
.numbers {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px 10px;
  background: #eff5f9;
  margin: 18px 0 4px;
  padding: 14px 20px;
}
.numbers dt,
.meta {
  font-size: 16px;
  color: #455a70;
}
.numbers dd {
  font: 600 25px/1.4 Arial;
  color: var(--navy);
  margin: 3px 0 0;
  font-variant-numeric: tabular-nums;
}
.numbers span {
  font: 16px Arial;
  color: #435569;
}
.meta {
  gap: 6px;
}
.timeline {
  height: 20px;
  background: #eaf0f5;
  position: relative;
  margin: 13px 0 8px;
}
.timeline button {
  position: absolute;
  top: 0;
  height: 100%;
  padding: 0;
  border: 1px solid white;
  border-radius: 0;
}
.timeline button.active,
.timeline button:hover {
  outline: 2px solid #112c46;
  outline-offset: 2px;
  z-index: 1;
}
.motion h3 {
  margin: 20px 0 8px;
}
.ledger {
  max-height: 440px;
  margin-top: 10px;
}
.ledger button {
  white-space: normal;
  text-align: left;
}
.plot,
.sourcefilm {
  min-width: 0;
}
.plot :deep(.paper-plate) {
  max-width: 560px;
}
@media (max-width: 1220px) {
  .focus {
    grid-template-columns: minmax(277px, 0.84fr) minmax(0, 1.16fr);
  }
  .numbers {
    padding: 12px;
  }
}
@media (max-width: 780px) {
  .focus {
    grid-template-columns: 1fr;
    gap: 8px;
  }
  .numbers {
    grid-template-columns: repeat(2, 1fr);
  }
  .transport {
    gap: 6px;
  }
}
</style>
