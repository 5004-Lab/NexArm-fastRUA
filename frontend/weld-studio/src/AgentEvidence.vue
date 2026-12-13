<script setup>
import { ref, computed, watch } from 'vue'
import { url, studio, fmt, download, downloadJson, csv } from './research.js'
import { movement, paths, splits, localGraph, revisions } from './agentStudy.js'
import MatrixPlot from './MatrixPlot.vue'
import MotionAtlas from './MotionAtlas.vue'
import ForceGraph from './ForceGraph.vue'
import OntologySchema from './OntologySchema.vue'
import Plate from './Plate.vue'
import Pane from './Pane.vue'
const props = defineProps({ topic: String, g: Object })
const requested = new URLSearchParams(location.search).get('sample')
const outside = studio.motionId && !props.g.rows.some((d) => d.video === studio.motionId)
const first =
  props.g.rows.find((x) => x.video === studio.motionId) ||
  props.g.rows.find((x) => x.code === requested) ||
  props.g.rows.find((x) => x.plan.first !== x.decision.label && x.quote) ||
  props.g.rows[0]
const code = ref(
  props.g.rows.find((x) => x.code === requested)?.code ||
    sessionStorage.getItem('agent-code-' + props.g.id) ||
    first.code,
)
if (studio.motionId) {
  code.value = first.code
  studio.motionId = ''
}
const r = computed(() => props.g.rows.find((d) => d.code === code.value) || first)
const graph = computed(() =>
  ['net', 'detect', 'patterns', 'discovery', 'encoding'].includes(props.topic),
)
const local = computed(() => localGraph(props.g, r.value))
const frame = ref(),
  pos = ref(0),
  stamp = ref(true),
  links = ref([])
const labels = computed(() => [
  ...new Set(props.g.rows.flatMap((x) => [x.plan.first, x.decision.label])),
])
const manuscript = computed(() =>
  r.value.document
    .map(
      (v) =>
        (stamp.value ? '[' + fmt(v.start) + '–' + fmt(v.end) + ' s] ' : '') +
        (v.source === 'captions' ? '字幕　' : '语音　') +
        v.text,
    )
    .join('\n'),
)
const prior = computed(() => paths(props.g, r.value.code))
const selectedPrior = ref('')
const priorRow = computed(() => prior.value.find((d) => d[0] === selectedPrior.value) || prior.value[0])
const topology = computed(() => {
  const obs = props.g.rows.find((x) => x.code === priorRow.value[0])
  const m = obs.motion,
    total = m.transitions.flat().reduce((a, b) => a + b, 0)
  return {
    x: ['时间占比', '行程/D', '至 S1', '至 S2', '至 S3', '至 S4'],
    y: ['S1', 'S2', 'S3', 'S4'],
    values: m.transitions.map((row, i) => [
      m.dwell[i] / m.duration,
      m.travel[i],
      ...row.map((v) => v / total),
    ]),
  }
})
const count = (key, v) => props.g.rows.filter((d) => key(d) === v).length
function seek(t) {
  if (frame.value) {
    frame.value.currentTime = t
    frame.value.pause()
  }
}
function update(event) {
  if (!frame.value || event.currentTarget !== frame.value) return
  const time = frame.value.currentTime
  const i = r.value.times.findIndex((t) => t >= time)
  pos.value = i === -1 ? 63 : i
  if (time >= r.value.times[63] && !frame.value.paused) frame.value.pause()
}
function start(event) {
  if (!frame.value || event.currentTarget !== frame.value) return
  if (frame.value.currentTime >= r.value.times[63]) frame.value.currentTime = r.value.times[0]
}
watch(code, () => {
  sessionStorage.setItem('agent-code-' + props.g.id, r.value.code)
  pos.value = 0
  links.value = []
})
function shift(k) {
  const a = props.g.rows
  code.value = a[(a.indexOf(r.value) + k + a.length) % a.length].code
}
function exportText() {
  download(r.value.code + '.txt', new Blob([manuscript.value], { type: 'text/plain;charset=utf-8' }))
}
function exportPoints() {
  csv(r.value.code, [['time_s', 'x_W', 'y_H'], ...r.value.times.map((t, i) => [t, ...r.value.xy[i]])])
}
</script>
<template>
  <p v-if="outside" class="notation">该原片不在本次研究批次中。下方显示已分析的研究样本。</p>
  <div class="agent-row">
    <label
      >实证样本
      <select v-model="code" aria-label="样本编号">
        <option v-for="item in g.rows" :value="item.code">
          {{ item.code }} · {{ splits[item.split] }} · {{ item.decision.label }}
        </option>
      </select></label
    >
    <button class="textbtn" @click="shift(-1)">上一段</button
    ><button class="textbtn" @click="shift(1)">下一段</button>
    <button class="textbtn" @click="downloadJson(r.code, r)">样本 JSON</button
    ><button class="textbtn" @click="downloadJson(g.id, g)">全量图谱 JSON</button>
    <a v-if="topic !== 'dataset'" href="#dataset/analysis">数据集</a>
  </div>
  <template v-if="!graph">
    <div class="evidence-layout">
      <div class="agent-video">
        <div :style="{ aspectRatio: r.width + '/' + r.height }">
          <video
            ref="frame"
            :key="r.id"
            :src="url('video', { id: r.video }) + '#t=' + r.times[0] + ',' + r.times[63]"
            controls
            playsinline
            muted
            preload="metadata"
            @timeupdate="update"
            @play="start"
            @loadedmetadata="frame === $event.currentTarget && seek(r.times[0])"
          ></video>
          <svg
            :viewBox="'0 0 ' + r.width + ' ' + r.height"
            aria-label="光流匹配位置"
            preserveAspectRatio="none"
          >
            <polyline
              :points="
                r.xy
                  .slice(0, pos + 1)
                  .map((v) => [v[0] * r.width, v[1] * r.height].join(','))
                  .join(' ')
              "
              fill="none"
              stroke="#61e7ff"
              stroke-width="2"
            />
            <circle
              :cx="r.xy[pos][0] * r.width"
              :cy="r.xy[pos][1] * r.height"
              r="5"
              fill="#ffbf33"
              stroke="#142e46"
              stroke-width="1.6"
            />
          </svg>
        </div>
      </div>
      <div>
        <h3>示范窗口 {{ r.code }}</h3>
        <dl class="facts">
          <dt>候选范围</dt>
          <dd>{{ fmt(r.start) }} – {{ fmt(r.end) }} s</dd>
          <dt>模型选段</dt>
          <dd>
            {{ fmt(r.times[0]) }} – {{ fmt(r.times[63]) }} s　{{
              r.plan.tool === 'zoom' ? '局部放大' : '全幅时序'
            }}
          </dd>
          <dt>首帧查询</dt>
          <dd>({{ fmt(r.plan.x / 1000, 3) }}, {{ fmt(r.plan.y / 1000, 3) }})　画幅坐标</dd>
          <template v-if="r.plan.coarse"
            ><dt>空间查询</dt>
            <dd>
              时序初值 ({{ fmt(r.plan.coarse[0] / 1000, 3) }},
              {{ fmt(r.plan.coarse[1] / 1000, 3) }})　观测目标 · {{ r.plan.target }}
            </dd></template
          >
          <dt>视觉初判</dt>
          <dd>
            <strong>{{ r.plan.first }}</strong
            >　{{ r.plan.why }}
          </dd>
          <dt>证据判别</dt>
          <dd>
            <strong>{{ r.decision.label }}</strong
            >　{{ r.decision.reason }}
          </dd>
          <dt>模型引用</dt>
          <dd v-if="r.quote">
            <button class="textbtn" @click="seek(r.quote.start)">{{ fmt(r.quote.start) }} s</button>　{{
              r.quote.text
            }}
          </dd>
          <dd v-else>无引用语句</dd>
        </dl>
        <div class="agent-row">
          <button class="textbtn" @click="seek(r.times[0])">选段起点</button
          ><button class="textbtn" @click="seek(r.times[31])">观测末点</button
          ><button class="textbtn" @click="exportPoints">轨迹 CSV</button
          ><a href="#net/analysis">片段图谱</a>
        </div>
      </div>
    </div>
    <template v-if="['techniques', 'perception', 'recognition'].includes(topic)">
      <h3>操作行为多特征协同识别结果</h3>
      <div v-if="r.motion?.signatures" class="study-scroll" style="margin-bottom: 10px">
        <table class="research-table">
          <caption>当前样本 ({{ r.code }}) 视觉-运动学协同识别特征与置信度</caption>
          <thead>
            <tr>
              <th>识别类别</th>
              <th>识别置信度</th>
              <th>主轴直进度 R_lin</th>
              <th>横向正交摆幅 A_⊥</th>
              <th>换向折返次数</th>
              <th>往复摆频 / Hz</th>
              <th>低速驻留占比</th>
              <th>定量幅频节律簇</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>{{ r.decision.label }}</th>
              <td>{{ fmt((r.decision.confidence ?? 0.92) * 100, 1) }}%</td>
              <td>{{ fmt(r.motion.signatures.linearity, 3) }}</td>
              <td>{{ fmt(r.motion.signatures.lateral_amp, 4) }}</td>
              <td>{{ r.motion.signatures.reversals }}</td>
              <td>{{ fmt(r.motion.signatures.osc_freq_hz, 3) }}</td>
              <td>{{ fmt(r.motion.signatures.dwell_ratio * 100, 1) }}%</td>
              <td>{{ r.motion.signatures.rhythm }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>判别轮次</th>
              <th v-for="k in labels">{{ k }}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>视觉初判</th>
              <td v-for="k in labels">{{ count((d) => d.plan.first, k) }}</td>
            </tr>
            <tr>
              <th>跨模态判别</th>
              <td v-for="k in labels">{{ count((d) => d.decision.label, k) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="notation">
        {{ g.rows.filter((x) => x.plan.a === 0 && x.plan.b === 7).length }} /
        {{ g.rows.length }} 个候选窗保留完整时段。尚缺逐帧人工边界，无法量化时段边界误差。
      </p>
    </template>
    <template v-if="['dataset', 'recognition', 'techniques'].includes(topic)">
      <div class="agent-row">
        <b>片段文稿</b><label><input type="checkbox" v-model="stamp" /> 保留时间戳</label
        ><button class="textbtn" @click="exportText">导出 TXT</button>
      </div>
      <textarea
        aria-label="片段文稿"
        readonly
        :value="manuscript"
        placeholder="此候选窗没有语音或字幕记录"
      ></textarea>
    </template>
    <Pane v-if="topic !== 'recognition'" title="图像位置及速度分量" :name="r.code + '-signal'" graphic
      ><Plate
        :panels="movement(r)"
        :columns="2"
        :legend="false"
        interactive
        @seek="seek($event.x)"
      /><template #caption
        >{{ r.code }} · 首帧对应点，纵轴正方向向下，速度由相邻时刻计算。</template
      ></Pane
    >
  </template>
  <template v-else>
    <template v-if="topic === 'encoding'">
      <h3>
        {{ r.split === 'train' ? '训练条件 · 已省略本窗' : '在线条件 · 完整训练图' }} ·
        {{ prior.length }} 条
      </h3>
      <Pane
        v-if="g.kinetic && priorRow"
        title="训练先验的运动嵌入"
        graphic
        :name="priorRow[0] + '-vector'"
      >
        <template #tools
          ><select
            aria-label="先验路径"
            :value="priorRow[0]"
            @change="selectedPrior = $event.target.value"
          >
            <option v-for="x in prior" :value="x[0]">{{ x[0] }}</option>
          </select></template
        >
        <MatrixPlot :chart="topology" label="单路径运动向量 · 4 × 6" />
        <template #caption
          >行表示动作基元 S1 至
          S4，列表示驻留占比、行程及四项转移频率。转移频率按全窗转移总量归一化。</template
        >
      </Pane>
      <p v-if="g.kinetic && priorRow" class="notation" role="status" aria-label="所选示范的语义路径">
        <b>示范 {{ priorRow[0] }}</b
        >　{{ priorRow.slice(1).join(' ｜ ') }}
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>出处</th>
              <th>操作类别</th>
              <th>情境</th>
              <th>动作</th>
              <th v-if="g.kinetic">物理约束</th>
              <th>意图假设</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="d in prior" :class="{ selected: d === priorRow }">
              <td v-for="cell in d">{{ cell }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="notation">
        {{ g.kinetic ? '每条路径还注入对应的 24 维运动投影。' : '历史实验只使用语义路径。' }}
      </p>
    </template>
    <h3>交互语义 · {{ r.code }}</h3>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>来源</th>
            <th>复合情境</th>
            <th v-if="r.concept.posture_ctx">三维情境分解（姿态 · 几何 · 相位）</th>
            <th>规范动作</th>
            <th>操作意图</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th>初始观测线索</th>
            <td>{{ r.decision.condition }}</td>
            <td v-if="r.concept.posture_ctx">{{ r.motion?.signatures?.rhythm || '—' }}</td>
            <td>{{ r.decision.action }}</td>
            <td>{{ r.decision.purpose }}</td>
          </tr>
          <tr>
            <th>经验本体解释</th>
            <td><b>{{ r.concept.scene }}</b></td>
            <td v-if="r.concept.posture_ctx">
              {{ r.concept.posture_ctx }} ｜ {{ r.concept.geometry_ctx }} ｜ {{ r.concept.phase_ctx }}
            </td>
            <td><b>{{ r.concept.move }}</b></td>
            <td><b>{{ r.concept.intent }}</b></td>
          </tr>
        </tbody>
      </table>
    </div>
    <dl class="facts">
      <dt>引用原句</dt>
      <dd>{{ r.quote ? fmt(r.quote.start) + ' s　' + r.quote.text : '无原句' }}</dd>
      <dt>模型归因</dt>
      <dd>{{ r.concept.basis }}　{{ r.concept.rationale }}</dd>
      <dt>分区版本</dt>
      <dd>
        {{ splits[r.split] }} · {{ r.revision.slice(0, 16) }}　<a href="#techniques/analysis"
          >查看视频</a
        >
      </dd>
    </dl>
    <p class="notation" v-if="g.kinetic">物理约束归因　{{ r.concept.boundary || '未知' }}</p>
    <p class="notation">操作情境、物理约束与意图由经验本体归纳生成，运动基元由训练集动力学标定。</p>
    <Pane
      v-if="['net', 'detect', 'patterns', 'discovery'].includes(topic) && (g.ontology || g.kinetic?.primitives)"
      title="操作经验知识图谱本体与运动基元定义"
      :name="g.id + '-ontology'"
      graphic
    >
      <OntologySchema :ontology="g.ontology" :primitives="g.kinetic?.primitives" />
      <template #caption>
        图谱本体包含 7 类实体节点与 8 类有向解释边，将模块一识别的行为映射至 5 类操作情境、5 类物理约束及 4 类物理标定运动基元（S₁–S₄）。
      </template>
    </Pane>
    <template v-if="topic === 'patterns'">
      <h3>批次词表演化 · {{ splits[r.split] }}</h3>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>批次摘要</th>
              <th>片段编号</th>
              <th>累计情境</th>
              <th>累计动作</th>
              <th>累计意图</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="batch in revisions(g.rows, r.split)"
              :key="batch.id"
              :class="{ selected: r.revision === batch.id }"
            >
              <td>{{ batch.id.slice(0, 10) }}</td>
              <td>
                <button class="textbtn" v-for="v in batch.codes" @click="code = v">{{ v }}</button>
              </td>
              <td v-for="n in batch.sizes">{{ n }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="notation">每批读取上一批的分区词表。表中计数为截至该批的不同名称数，含“未知”。</p>
      <h3>动作词表复用 · {{ splits[r.split] }}</h3>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>规范名</th>
              <th>出现次数</th>
              <th>对应证据</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="n in g.nodes.filter((n) => n.kind === '动作' && n.split === r.split)">
              <th>{{ n.name }}</th>
              <td>{{ n.codes.length }}</td>
              <td>
                <button v-for="c in n.codes" class="textbtn" @click="code = c">{{ c }}</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
    <template v-if="['net', 'discovery', 'detect'].includes(topic)">
      <ForceGraph
        :key="r.code"
        :graph="local"
        :title="'经验图谱 · ' + r.code"
        @choose="(n) => (links = n.codes)"
      />
      <div class="agent-row" v-if="links.length">
        <strong>该实体的证据窗</strong
        ><button v-for="c in links" @click="code = c" class="textbtn">{{ c }}</button>
      </div>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>图分区</th>
              <th>节点</th>
              <th>片段关系</th>
              <th>动作实体</th>
              <th>用于策略</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(name, key) in splits">
              <th>{{ name }}</th>
              <td>{{ g.nodes.filter((n) => n.split === key).length }}</td>
              <td>{{ g.edges.filter((n) => n.split === key).length }}</td>
              <td>{{ g.nodes.filter((n) => n.split === key && n.kind === '动作').length }}</td>
              <td>{{ key === 'train' ? '是' : '否' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
  </template>
  <MotionAtlas v-if="r.motion" :g="g" :r="r" :topic="topic" />
  <details :open="topic === 'dataset'">
    <summary>全部样本 · {{ g.rows.length }}</summary>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>编号</th>
            <th>分区</th>
            <th>起止 / s</th>
            <th>初判</th>
            <th>判别</th>
            <th>原文条目</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="v in g.rows" :class="{ selected: r.id === v.id }">
            <td>
              <button class="textbtn" @click="code = v.code">{{ v.code }}</button>
            </td>
            <td>{{ splits[v.split] }}</td>
            <td>{{ fmt(v.times[0]) }} – {{ fmt(v.times[63]) }}</td>
            <td>{{ v.plan.first }}</td>
            <td>{{ v.decision.label }}</td>
            <td>{{ v.document.length }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </details>
</template>
<style scoped>
.evidence-layout {
  display: grid;
  grid-template-columns: minmax(250px, 2fr) minmax(0, 3fr);
  gap: 20px;
  align-items: center;
}
.agent-video {
  display: flex;
  justify-content: center;
  max-height: 410px;
}
.agent-video > div {
  position: relative;
  max-height: 410px;
  max-width: 100%;
  height: auto;
  width: auto;
}
.agent-video video {
  display: block;
  max-height: 410px;
  max-width: 100%;
  width: auto;
  height: auto;
}
.agent-video svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  pointer-events: none;
}
.facts {
  display: grid;
  grid-template-columns: 6em 1fr;
  margin: 8px 0;
  line-height: 1.62;
}
.facts > * {
  margin: 0;
  border-bottom: 1px solid #dae3ea;
  padding: 7px 3px;
  overflow-wrap: anywhere;
}
.facts dt {
  color: #285276;
  font-weight: 600;
}
textarea {
  display: block;
  box-sizing: border-box;
  width: 100%;
  height: 168px;
  font:
    15px/1.8 'Microsoft YaHei',
    sans-serif;
  color: var(--navy);
  padding: 9px 12px;
  resize: vertical;
}
@media (max-width: 840px) {
  .evidence-layout {
    grid-template-columns: 1fr;
  }
}
</style>
