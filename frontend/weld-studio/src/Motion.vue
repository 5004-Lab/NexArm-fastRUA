<script setup>
import { computed, ref, watch, onBeforeUnmount } from 'vue'
import {
  useRecord,
  studio,
  submit,
  recent,
  url,
  fmt,
  csv,
  videoNo,
  rememberVideo,
  downloadJson,
} from './research.js'
import { compareVideo } from './videoNumbers.js'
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
const catalog = computed(() =>
  (index.value?.clips || []).map((c) => ({ ...c, number: videoNo(c.id) })).sort(compareVideo),
)
const rows = computed(() =>
  catalog.value.flatMap((c) => c.segments.map((s, i) => ({ ...s, id: c.id, number: c.number, i }))),
)
const counts = computed(() =>
  Object.fromEntries(
    Object.keys(labels.value).map((k) => [k, rows.value.filter((s) => s.label === k).length]),
  ),
)
const target = (label) => ['straight', 'zigzag', 'crescent', 'triangle'].includes(label)
const groups = computed(() => Object.keys(labels.value).filter((k) => target(k) || counts.value[k]))
const covered = computed(() => rows.value.filter((s) => target(s.label)).length)
const rank = (s) =>
  (target(s.label) ? 100 : 0) +
  (s.reason.includes('一致') && !s.reason.includes('不一致') ? 25 : 0) +
  (s.timing?.marks?.length ? -15 : 0) +
  s.end -
  s.start
const best = (arr) => arr.slice().sort((a, b) => rank(b) - rank(a))[0]
const raw = computed(() => studio.overview.clips.find((c) => c.id === id.value))
const part = computed(() => video.value?.segments[studio.motionIndex])
let keepStart = null
watch(video, (record) => {
  if (!record?.segments.length) return
  rememberVideo('motion', id.value)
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
  choose(best(filtered.value.filter((s) => s.id === uid)) || { id: uid })
}
watch(index, (x) => {
  if (!x) return
  if (!id.value) {
    const saved = localStorage.getItem('weld-video-motion')
    const previous = catalog.value.find((c) => c.number === saved)
    if (previous) chooseClip(previous.id)
    else
      choose(
        best(rows.value) ||
          catalog.value[0] ||
          studio.overview.clips.find((c) => c.dataset === 'teaching'),
      )
  }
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
const filtered = computed(() => rows.value.filter((s) => !filter.value || s.label === filter.value))
const choices = computed(() =>
  catalog.value.filter((c) => !filter.value || c.segments.some((s) => s.label === filter.value)),
)
const windows = computed(() => filtered.value.filter((s) => s.id === id.value))
function selectGroup(key) {
  filter.value = key
  if (!filtered.value.some((s) => s.id === id.value && s.i === studio.motionIndex))
    choose(best(filtered.value))
}
function inspect(s) {
  choose(s)
  document.querySelector('.motion .files')?.scrollIntoView({ block: 'center' })
}
function downloadResults() {
  csv('motion-results', [
    [
      '视频编号',
      '开始 / s',
      '结束 / s',
      '候选手法',
      ...summary.map(([, name, unit]) => name + ' / ' + unit),
      '局部区间起点 / s',
      '局部区间终点 / s',
    ],
    ...filtered.value.map((s) => [
      s.number,
      s.start,
      s.end,
      labels.value[s.label],
      ...summary.map(([k]) => s.features?.[k]),
      s.support_interval?.[0],
      s.support_interval?.[1],
    ]),
  ])
}
const sourceTime = computed(() => (part.value ? stamp(part.value) : ''))
const rateMarks = computed(() =>
  [...new Set((part.value?.timing?.marks || []).map((m) => m.text))].join('、'),
)
const evidence = computed(() => part.value?.evidence)
const clipName = computed(
  () => videoNo(id.value) + '-' + String(studio.motionIndex + 1).padStart(2, '0'),
)
function downloadTrace() {
  const s = part.value
  csv(clipName.value, [
    [
      'video_number',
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
      return [videoNo(id.value), s.label, t, rateMarks.value, a, b, v, p?.[2], p?.[3], h]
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
    <div class="result-strip" aria-label="手法统计" :style="{ '--groups': groups.length + 1 }">
      <button :aria-pressed="!filter" @click="selectGroup('')">
        <div class="stat-name">全部片段</div>
        <strong>{{ rows.length }}</strong> <span class="unit">段</span>
      </button>
      <button
        v-for="k in groups"
        :key="k"
        :disabled="!counts[k]"
        :aria-pressed="filter === k"
        @click="selectGroup(k)"
      >
        <div class="stat-name">{{ labels[k] }}</div>
        <strong :style="{ color: color[k] }">{{ counts[k] }}</strong> <span class="unit">段</span>
      </button>
    </div>
    <div class="motion-bank dock">
      <div class="dock-title">
        <b>视频 {{ catalog.length }} 部</b>
        <span
          >四类候选 {{ covered }} / {{ rows.length }} 段<span v-if="rows.length"
            >　覆盖率 {{ fmt((100 * covered) / rows.length, 1) }}%</span
          ></span
        >
        <button class="textbtn" @click="downloadResults">导出结果 CSV</button>
      </div>
      <div v-if="id" class="controls files">
        <label
          >视频编号<select :value="id" aria-label="分析原片" @change="chooseClip($event.target.value)">
            <option v-if="!choices.some((c) => c.id === id)" :value="id">{{ videoNo(id) }}</option>
            <option v-for="c in choices" :key="c.id" :value="c.id">{{ c.number }}</option>
          </select></label
        >
        <label v-if="part"
          >片段<select aria-label="操作片段" v-model.number="studio.motionIndex">
            <option v-for="s in windows" :value="s.i" :key="s.i">
              {{ stamp(s) }} · {{ labels[s.label] }}
            </option>
          </select></label
        >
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
    </div>
    <p v-if="loading || busy" role="status" class="notice">{{ busy ? '识别中' : '载入结果…' }}</p>
    <p v-else-if="!video && !busy && !recordError">该视频暂无手法识别结果。</p>
    <p v-else-if="video && !part" class="notice">无有效运动片段。</p>
    <template v-if="video && part">
      <div
        class="focus"
        :style="{ '--ratio': video.size[0] / video.size[1] }"
        :class="{ portrait: video.size[0] < video.size[1] }"
      >
        <div class="sourcefilm dock">
          <div class="dock-title sub">
            <b>视频 {{ videoNo(id) }}</b
            ><label v-if="observed"><input type="checkbox" v-model="show" /> 轨迹</label>
          </div>
          <div class="screen">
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
        <div class="plot dock">
          <div class="dock-title sub">
            <b>{{ overlayMode === 'phase' ? '三角运条周期形态' : '二维运动轨迹' }}</b>
            <div class="seg" v-if="trace">
              <button :aria-pressed="overlayMode === 'local'" @click="overlayMode = 'local'">
                局部坐标
              </button>
              <button :aria-pressed="overlayMode === 'image'" @click="overlayMode = 'image'">
                图像坐标
              </button>
              <button
                v-if="loop"
                :aria-pressed="overlayMode === 'phase'"
                @click="overlayMode = 'phase'"
              >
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
          <div v-if="!trace" class="missing">无连续轨迹</div>
          <div class="outcome">
            <strong :style="{ color: color[part.label] }"
              >{{ labels[part.label] }}{{ target(part.label) ? '候选' : '' }}</strong
            >
            <span>{{ stamp(part) }}</span>
            <span v-if="loop">主周期 {{ fmt(loop.period) }} s</span>
            <button v-if="advance" class="textbtn" @click="seek(advance.start)">
              局部 {{ stamp(advance) }}
            </button>
            <span v-if="evidence.scene_disagreement" class="caution">场景分歧</span>
            <span v-if="rateMarks" class="caution">{{ rateMarks }}</span>
          </div>
        </div>
      </div>
      <dl class="numbers dock" v-if="trace">
        <div v-for="[key, label, unit] in summary" :key="key">
          <dt>{{ label }}</dt>
          <dd>
            {{ fmt(part.features[key]) }} <span v-if="part.features[key] != null">{{ unit }}</span>
          </dd>
        </div>
      </dl>
      <div class="split meta">
        <span
          >视频 {{ videoNo(id) }}　{{ video.size.join(' × ') }} px　{{ evidence.observations }} 帧</span
        >
        <div class="actions">
          <button v-if="trace" class="textbtn" @click="downloadTrace">片段 CSV</button>
          <button class="textbtn" @click="downloadJson(videoNo(id), video)">原片 JSON</button>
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
      </template>
      <template v-if="page === 'trajectory' && trace">
        <Pane title="局部坐标分解" graphic :name="clipName + '-position'"
          ><Plate :panels="signals" :columns="2" interactive @seek="seek($event.x)"
        /></Pane>
      </template>
      <section v-if="page === 'techniques'" class="ledger dock">
        <div class="dock-title">
          <b>片段结果 · {{ filtered.length }} 段</b>
          <select
            :value="filter"
            @change="selectGroup($event.target.value)"
            aria-label="按识别结果筛选"
          >
            <option value="">全部手法</option>
            <option v-for="k in groups" :key="k" :value="k" :disabled="!counts[k]">
              {{ labels[k] }}
            </option>
          </select>
        </div>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>视频编号</th>
                <th>时间区间 / s</th>
                <th>候选手法</th>
                <th v-for="[k, name, unit] in summary" :key="k">{{ name }} / {{ unit }}</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="s in filtered"
                :key="s.id + s.i"
                :class="{ current: id === s.id && studio.motionIndex === s.i }"
                @click="inspect(s)"
              >
                <td>
                  <button class="textbtn">{{ s.number }}</button>
                </td>
                <td>{{ fmt(s.start) }} – {{ fmt(s.end) }}</td>
                <td :style="{ color: color[s.label] }">{{ labels[s.label] }}</td>
                <td v-for="[k] in summary" :key="k">{{ fmt(s.features?.[k]) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
      <Pane v-if="trace" title="四项运动特征" graphic :name="clipName + '-features'">
        <Plate :panels="features" :legend="false" :columns="2" interactive @seek="seek($event.x)" />
      </Pane>
    </template>
  </section>
</template>
<style scoped>
.motion {
  container-type: inline-size;
}
.motion .result-strip {
  grid-template-columns: repeat(var(--groups), minmax(0, 1fr));
}
.motion-bank {
  margin-bottom: 16px;
}
.motion-bank .dock-title {
  justify-content: flex-start;
  gap: 8px 22px;
}
.motion-bank .dock-title span {
  font-size: 15px;
  color: var(--muted);
}
.motion-bank .dock-title button {
  margin-left: auto;
}
.files {
  margin: 10px 16px;
  gap: 10px 18px;
}
.files label {
  font-size: 15px;
}
.files select {
  max-width: 100%;
}
.files label + label {
  margin-right: auto;
}
.focus {
  --max-h: clamp(355px, 44vh, 540px);
  display: grid;
  grid-template-columns: minmax(278px, 0.93fr) minmax(0, 1.07fr);
  gap: 16px;
}
.focus.portrait {
  grid-template-columns: minmax(300px, 0.72fr) minmax(0, 1.28fr);
}
.sourcefilm,
.plot {
  display: flex;
  flex-direction: column;
  align-items: stretch;
}
.sub {
  min-height: 52px;
}
.sub button,
.transport button,
.transport select {
  padding: 4px 9px;
  font-size: 14px;
}
.screen {
  display: grid;
  place-items: center;
  flex: 1;
  padding: 10px 10px 0;
}
.frame {
  width: min(100%, calc(var(--max-h) * var(--ratio)));
  position: relative;
  aspect-ratio: var(--ratio);
}
.plot :deep(svg) {
  max-height: var(--max-h);
}
.missing {
  flex: 1;
  display: grid;
  place-items: center;
  color: var(--muted);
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
.transport,
.outcome {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 10px 14px;
  font-size: 15px;
}
.transport output {
  white-space: nowrap;
}
.outcome {
  flex-wrap: wrap;
  justify-content: center;
  margin-top: auto;
}
.outcome strong {
  font-size: 17px;
}
.caution {
  color: #934500;
}
.numbers {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px 10px;
  background: white;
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
  margin-top: 12px;
}
.ledger .tablebox {
  margin: 0;
  max-height: 355px;
}
.ledger tr {
  cursor: pointer;
}
.ledger .current td {
  background: #e1f1ff;
}
.ledger td,
.ledger th {
  font-size: 14px;
  padding: 5px 12px;
}
.ledger td:nth-child(n + 4) {
  text-align: right;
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
@container (max-width:790px) {
  .focus,
  .focus.portrait {
    grid-template-columns: 1fr;
  }
  .motion .result-strip {
    display: flex;
    flex-wrap: wrap;
  }
  .motion .result-strip button {
    flex: 1 0 30%;
    padding: 8px 12px;
  }
  .numbers {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    padding: 12px;
  }
  .sub {
    padding: 8px;
  }
  .transport {
    gap: 6px;
    padding: 8px;
  }
}
</style>
