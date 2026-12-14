<script setup>
import { computed, ref, shallowRef, onMounted, onBeforeUnmount } from 'vue'
import { url, fmt } from './research.js'
import {
  root,
  colors,
  states,
  splitNames,
  nearestFrame,
  focusFrame,
  trajectoryPlots,
  localPlots,
} from './toolEvidence.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'

defineProps({ experiment: Boolean })
const rows = shallowRef([]),
  report = shallowRef(),
  code = ref(''),
  error = ref(''),
  movieError = ref(false),
  movie = ref(),
  step = ref(0),
  running = ref(false),
  overlay = ref(true)
const marks = {
  old: '原始光流',
  light: '亮区中心',
  raft: '同起点 RAFT',
  tip: '套筒端部',
  probe: '轮廓复核',
  rejected: '背景误检',
}
const requested = () => location.hash.split('/')[2] || ''
const row = computed(() => rows.value.find((x) => x.code === code.value))
const cur = computed(() => row.value?.frames[step.value])
const summary = computed(() => report.value?.all)
const validation = computed(() => report.value?.validation)
const kept = computed(() => report.value?.windows.filter((w) => w.stats.tip) || [])
const selected = computed(() => report.value?.windows.find((w) => w.code === code.value))
const veto = computed(() => rows.value.find((w) => w.frames.some((d) => d.rejected)))
const worst = computed(
  () =>
    report.value?.windows
      .filter((w) => w.stats.cycle)
      .sort((a, b) => b.stats.cycle.max - a.stats.cycle.max)[0],
)
const shown = computed(() => Object.keys(marks).filter((key) => cur.value?.[key]))
const plots = computed(() => trajectoryPlots(row.value))
const comparisons = computed(() => [...kept.value, { code: '合计', stats: summary.value }])
const stats = computed(() =>
  rows.value
    .filter((r) => r.semantic)
    .map((r) => ({
      code: r.code,
      score: r.semantic.filter((s) => s.margin > 0).length,
      n: r.semantic.length,
      stats: report.value.windows.find((w) => w.code === r.code).stats,
      split: r.split,
    })),
)
const run = computed(
  () => row.value.runs.find((r) => step.value >= r.lo && step.value <= r.hi) || row.value.runs[0],
)
const near = computed(() => localPlots(row.value, run.value))
const controller = new AbortController()
const read = async (file) => {
  const res = await fetch(root + file, { signal: controller.signal })
  if (!res.ok) throw new Error('无法读取观测记录 ' + res.status)
  return res.json()
}
function choose(id) {
  const r = rows.value.find((x) => x.code === id)
  if (!r) return
  stop()
  if (id !== code.value) movieError.value = false
  code.value = id
  step.value = focusFrame(r)
  history.replaceState(history.state, '', location.hash.split('/').slice(0, 2).join('/') + '/' + id)
  if (movie.value?.dataset.code === id) seek(step.value)
}
function sync() {
  if (row.value && requested() !== code.value) choose(requested())
}
onMounted(async () => {
  try {
    const [index, records] = await Promise.all([read('index.json'), read('evidence.json')])
    if (!records.length || records.length !== index.windows.length)
      throw new Error('观测记录不完整')
    rows.value = records
    report.value = index
    choose(
      records.find((r) => r.code === requested())?.code || kept.value[0]?.code || records[0].code,
    )
    window.addEventListener('hashchange', sync)
  } catch (e) {
    if (e.name !== 'AbortError') error.value = e.message
  }
})
let tick
function stop() {
  running.value = false
  cancelAnimationFrame(tick)
  movie.value?.pause()
}
function seek(i) {
  stop()
  const frames = row.value.frames
  step.value = Math.min(Math.max(0, i), frames.length - 1)
  if (movie.value?.readyState) movie.value.currentTime = frames[step.value].time
}
async function play() {
  if (running.value) {
    stop()
    return
  }
  if (step.value === row.value.frames.length - 1) seek(0)
  const m = movie.value
  try {
    await m.play()
  } catch {
    if (m === movie.value) movieError.value = true
    return
  }
  if (m !== movie.value) return
  running.value = true
  function loop() {
    if (!running.value || m !== movie.value) return
    const f = row.value.frames
    if (m.currentTime >= f.at(-1).time || m.ended) {
      seek(f.length - 1)
      return
    }
    step.value = nearestFrame(f, m.currentTime)
    tick = requestAnimationFrame(loop)
  }
  loop()
}
onBeforeUnmount(() => {
  controller.abort()
  stop()
  window.removeEventListener('hashchange', sync)
})
const cell = (x) => (x ? fmt(x.median) + ' / ' + fmt(x.p90) : '—')
const point = (p) => p?.map((v) => fmt(v, 1)).join('，') || '—'
</script>
<template>
  <section class="tool-evidence prose">
    <h2 v-if="experiment">6.12　工具端部定位复核</h2>
    <p v-if="!row" role="status">{{ error || '读取逐帧记录…' }}</p>
    <template v-else>
      <p class="finding">
        在 {{ summary.windows }} 个窗口中，{{ kept.length }} 个窗口可连续定位铜色套筒端部。有效观测
        {{ summary.tip }} 帧，其中 {{ summary.feed }} 帧可分析局部动作。<a
          href="#results/audit/legacy"
          >原光流评估</a
        >
      </p>
      <div class="agent-row commands">
        <label
          >窗口
          <select aria-label="定位窗口" :value="code" @change="choose($event.target.value)">
            <option v-for="w in report.windows" :key="w.code" :value="w.code">
              {{ w.code }} · {{ splitNames[w.split] }} ·
              {{ w.stats.tip ? w.stats.tip + ' 帧端部' : '无可靠端部' }}
            </option>
          </select></label
        >
        <button class="textbtn" v-for="w in kept" :key="w.code" @click="choose(w.code)">
          {{ w.code }}
        </button>
        <button v-if="veto" class="textbtn" @click="choose(veto.code)">背景误检</button>
        <button v-if="worst" class="textbtn" @click="choose(worst.code)">光流漂移</button>
        <a :href="root + 'evidence.csv'" download>逐帧 CSV</a
        ><a :href="root + 'evidence.json'" download>完整记录 JSON</a>
      </div>
      <div class="inspect">
        <div class="viewer">
          <div
            class="film"
            :style="{
              aspectRatio: row.width + '/' + row.height,
              maxWidth: (472 * row.width) / row.height + 'px',
            }"
          >
            <video
              :key="code"
              ref="movie"
              :data-code="code"
              :src="url('video', { id: row.video })"
              muted
              playsinline
              preload="auto"
              @loadedmetadata="seek(step)"
              @error="movieError = true"
              @click="play"
            />
            <svg
              v-if="overlay"
              :viewBox="'0 0 ' + row.width + ' ' + row.height"
              aria-label="工具定位叠加"
            >
              <line
                v-if="cur.shaft"
                :x1="cur.shaft[0]"
                :y1="cur.shaft[1]"
                :x2="cur.tip[0]"
                :y2="cur.tip[1]"
                stroke="#00ddff"
                stroke-width="2"
              />
              <g
                v-for="k in shown"
                :key="k"
                :transform="'translate(' + cur[k].join(' ') + ')'"
                fill="none"
              >
                <circle
                  :r="k === 'probe' ? 4 : k === 'tip' ? 10 : 7"
                  stroke="white"
                  stroke-width="4"
                />
                <circle
                  :r="k === 'probe' ? 4 : k === 'tip' ? 10 : 7"
                  :stroke="colors[k]"
                  stroke-width="2.6"
                />
              </g>
            </svg>
          </div>
          <span v-if="movieError" role="status">原片播放失败，逐帧数据仍可查看。</span>
        </div>
        <div class="details">
          <h3>
            {{ code }}　{{ fmt(cur.time, 3) }} s <span class="stage">{{ states[cur.state] }}</span>
          </h3>
          <div class="agent-row">
            <button class="textbtn" :disabled="movieError" @click="play">
              {{ running ? '暂停' : '播放片段' }}
            </button>
            <button class="textbtn" :disabled="!step" @click="seek(step - 1)">上一点</button>
            <span>{{ step + 1 }} / {{ row.frames.length }}</span>
            <button
              class="textbtn"
              :disabled="step === row.frames.length - 1"
              @click="seek(step + 1)"
            >
              下一点
            </button>
            <label><input type="checkbox" v-model="overlay" /> 标记</label>
          </div>
          <input
            class="slider"
            type="range"
            min="0"
            :max="row.frames.length - 1"
            :value="step"
            aria-label="观测时间"
            @input="seek(+$event.target.value)"
          />
          <div class="keys">
            <span v-for="k in shown" :key="k"
              ><i :style="{ borderColor: colors[k] }"></i>{{ marks[k] }}</span
            >
          </div>
          <table class="research-table">
            <tbody>
              <tr>
                <th>原始光流 / px</th>
                <td>{{ point(cur.old) }}</td>
                <th>亮区中心 / px</th>
                <td>{{ point(cur.light) }}</td>
              </tr>
              <tr>
                <th>套筒端部 / px</th>
                <td>{{ point(cur.tip) }}</td>
                <th>背景配准后 / px</th>
                <td>{{ point(cur.local) }}</td>
              </tr>
              <tr>
                <th>前后向分歧 / px</th>
                <td>{{ fmt(cur.gap) }}</td>
                <th>光流往返 / px</th>
                <td>{{ fmt(cur.cycle) }}</td>
              </tr>
              <tr>
                <th>端部可用帧</th>
                <td>{{ selected.stats.tip }} / {{ row.frames.length }}</td>
                <th>时序特征帧</th>
                <td>{{ selected.stats.feed }} / {{ row.frames.length }}</td>
              </tr>
            </tbody>
          </table>
          <p v-if="selected.stats.tip">
            蓝圈定位可见金属套筒端部，青线标记管身。局部坐标以连续段首帧为参照，不能据此推定焊丝接触点或三维位姿。
          </p>
          <p v-else-if="row.semantic">
            轮廓跟到了背景。语义复核未通过，保留误检位置供回看，整段不提取操作节律。
          </p>
          <p v-else>
            缺少连续可辨的套筒端部。原光流和亮区位置只供核对画面变化，不用于提取端部动作。
          </p>
        </div>
      </div>
      <Pane title="观测轨迹的空间一致性" :name="'observation-' + code" graphic>
        <Plate :panels="plots" :columns="2" label="原始光流和工具端部的同窗观测" />
        <template #caption
          >图 1　{{ code }}。坐标取自 {{ row.width }} ×
          {{ row.height }}
          采样画面。平面图纵轴向上，时序图采用自上而下的图像坐标。缺失帧断开。</template
        >
      </Pane>
      <template v-if="run">
        <h3>局部动作特征</h3>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>连续区间 / s</th>
                <th>推进量 / px</th>
                <th>摆幅 / px</th>
                <th>换向次数</th>
                <th>频率 / Hz</th>
                <th>低位移时长 / s</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="s in row.runs" :key="s.lo">
                <td>
                  <button class="textbtn" @click="seek(s.lo)">
                    {{ fmt(row.frames[s.lo].time) }}–{{ fmt(row.frames[s.hi].time) }}
                  </button>
                </td>
                <td>{{ fmt(s.advance) }}</td>
                <td>{{ fmt(s.amplitude) }}</td>
                <td>{{ s.turns }}</td>
                <td>{{ fmt(s.rate) }}</td>
                <td>{{ fmt(s.dwell, 3) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <Pane title="局部推进和换向" :name="'local-' + code" graphic>
          <Plate :panels="near" :columns="2" label="局部运动特征" />
          <template #caption
            >图 2　沿连续段净位移方向计算推进速度。横向摆幅取第 95 和第 5
            百分位数之差的一半。换向少于 5
            次时频率留空。低位移时长仅表示画面内的停留候选。</template
          >
        </Pane>
      </template>
      <h3>样本覆盖</h3>
      <p>
        {{ summary.sources }} 部原片共 {{ summary.windows }} 个窗口，{{ summary.n }} 帧。仅
        {{ kept.length }} 个窗口通过端部复核，来自
        {{ new Set(kept.map((w) => w.video)).size }} 部原片。原验证组
        {{ validation.windows }} 个窗口中有 {{ validation.light }} 帧检出亮区，{{ validation.tip }}
        帧通过端部复核。原有数据划分不变。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 1　几何候选的多帧语义复核
          </caption>
          <thead>
            <tr>
              <th>窗口</th>
              <th>原分组</th>
              <th>支持帧 / 抽样帧</th>
              <th>端部定位</th>
              <th>局部配准</th>
              <th>可计算特征</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="v in stats" :key="v.code" :class="{ selected: v.code === code }">
              <td>
                <button class="textbtn" @click="choose(v.code)">{{ v.code }}</button>
              </td>
              <td>{{ splitNames[v.split] }}</td>
              <td>{{ v.score }} / {{ v.n }}</td>
              <td>{{ v.stats.tip }}</td>
              <td>{{ v.stats.local }}</td>
              <td>{{ v.stats.feed }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h3>同起点跟踪对照</h3>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            表 2　非锚点帧上的轮廓偏差，中位数 / P90，单位 px，越低越好
          </caption>
          <thead>
            <tr>
              <th>窗口</th>
              <th>复核帧数</th>
              <th>同起点 RAFT</th>
              <th>锚点线性插值</th>
              <th>双向跟踪</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="w in comparisons" :key="w.code">
              <th>{{ w.code }}</th>
              <td>{{ w.stats.newErr?.n || 0 }}</td>
              <td>{{ cell(w.stats.raftErr) }}</td>
              <td>{{ cell(w.stats.linearErr) }}</td>
              <td>{{ cell(w.stats.newErr) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        RAFT
        从首个有效端点出发。线性插值和双向跟踪使用相同的前后锚点。其他帧上的轮廓重检只用于核对。检测器同源，表中偏差衡量内部一致性，无法证明真实定位精度或动作预测增益。
      </p>
      <details>
        <summary>方法及适用范围</summary>
        <p>
          在明亮画面提取铜色细长轮廓，每隔 4
          个采样点及末帧重定位。要求邻近帧的方向和位置一致。多点金字塔光流从两侧锚点传播，往返不一致的点不参与相似变换估计。两端预测相差超过
          10 px 时舍弃该帧。Qwen3-VL 对局部截图进行多数判决，排除窗框、反光等误检。
        </p>
        <p>
          局部配准取端部前方的邻域纹理，排除管身区域，用双向稳健估计抵消画面整体运动。参考面可能包含夹具或背景。有效连续段至少
          12 个采样点且持续 1 s。整段分析使用后续帧，不能直接作为在线预测的历史输入。
        </p>
        <p>
          每段噪声尺度 ε 取双向分歧中位数的一半，下限 1 px。横向回撤达到 3ε
          计作换向，间隔两个换向点的周期中位数取倒数估计频率。持续至少 0.25 s 且点位保持在 2ε
          范围内记作低位移。
        </p>
      </details>
      <a href="#results/audit/legacy">查看原验证组的光流往返诊断</a>
    </template>
  </section>
</template>
<style scoped>
.tool-evidence {
  font-variant-numeric: tabular-nums;
}
.commands,
.keys,
.details .agent-row {
  display: flex;
  align-items: center;
  gap: 10px 16px;
  flex-wrap: wrap;
}
.finding {
  margin: 0 0 12px;
  line-height: 1.65;
}
.commands {
  margin: 12px 0 18px;
}
.commands select {
  max-width: 100%;
  padding: 6px 9px;
}
.inspect {
  display: grid;
  grid-template-columns: minmax(270px, 0.86fr) minmax(470px, 1.14fr);
  gap: 24px;
  align-items: center;
  margin: 14px 0 22px;
}
.viewer {
  min-width: 0;
}
.film {
  position: relative;
  width: 100%;
  margin: auto;
}
.film video,
.film svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
.film video {
  cursor: pointer;
}
.film svg {
  pointer-events: none;
}
.stage {
  font-size: 16px;
  color: #00649e;
  margin-left: 12px;
}
.keys i {
  display: inline-block;
  border: 3px solid;
  border-radius: 50%;
  width: 12px;
  height: 12px;
  margin-right: 6px;
}
.keys {
  margin: 4px 0 12px;
}
.slider {
  width: 100%;
  margin: 14px 0;
  accent-color: #00669b;
}
.details h3 {
  margin: 0 0 12px;
}
.details p {
  margin: 12px 0 0;
}
.details table {
  font-size: 15px;
}
.tool-evidence .research-table td,
.tool-evidence .research-table th {
  padding: 8px 9px;
}
.tool-evidence .selected td {
  background: #e8f4fd;
}
.tool-evidence details {
  margin: 18px 0;
}
.tool-evidence summary {
  cursor: pointer;
  font-weight: bold;
}
.tool-evidence .study-scroll,
.details {
  min-width: 0;
  overflow: auto;
}
@media (max-width: 1180px) {
  .inspect {
    grid-template-columns: 1fr;
  }
  .details table {
    min-width: 435px;
  }
}
</style>
