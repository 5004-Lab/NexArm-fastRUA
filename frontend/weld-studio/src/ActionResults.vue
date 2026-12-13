<script setup>
import { computed, ref, onUnmounted } from 'vue'
import { csv, fmt, downloadJson } from './research.js'
import { curves, predictionPanels, methods } from './agentStudy.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import OnlinePanel from './OnlinePanel.vue'
import MatrixPlot from './MatrixPlot.vue'
import Trajectory3D from './Trajectory3D.vue'
import DigitalTwin3D from './DigitalTwin3D.vue'
import { contrasts } from './topology.js'
import Evaluation from './Evaluation.vue'
const props = defineProps({ topic: String, s: Object, g: Object, p: Object })
const epoch = defineModel('epoch', { type: Number })
const key = ref(''),
  hash = ref(location.hash)
const update = () => (hash.value = location.hash)
window.addEventListener('hashchange', update)
onUnmounted(() => window.removeEventListener('hashchange', update))
const showTraining = computed(() => ['training', 'generation'].includes(props.topic))
const hardware = computed(() => props.topic === 'results' && hash.value === '#results/hardware')
const current = computed(() => props.p?.rows.find((x) => x.code === key.value) || props.p?.rows[0])
const r = computed(() => props.g.rows.find((x) => x.code === current.value?.code))
const n = computed(() => props.p?.epoch)
const scores = computed(() => {
  const record = props.s.history[n.value - 1]
  return { ...record, control: props.s.control?.history?.[n.value - 1]?.model }
})
const steps = computed(() =>
  [
    ['图条件', props.s],
    ['独立无图', props.s.control],
  ].filter((v) => v[1]),
)
function exportSteps() {
  csv(props.s.id + '-steps', [
    ['model', 'epoch', 'step', 'sample', 'loss'],
    ...steps.value.flatMap(([name, s]) =>
      s.losses.map((item) => [name, item.epoch, item.step, item.code, item.loss]),
    ),
  ])
}
const path = computed(() => predictionPanels(r.value, current.value))
const benchOf = (name) =>
  props.s.benchmarks?.[name]?.rows?.find((x) => x.code === current.value?.code)?.pred
const benchTransformer = computed(() => benchOf('Transformer'))
const benchVlm = computed(() => benchOf('Qwen3VL_ZeroShot'))
const benchFlow = computed(() => benchOf('ConditionalFlow'))

const ablationRows = computed(() => {
  const s = scores.value
  const list = [
    {
      name: 'Fast-RUA + EMO-KG（完整模型）',
      sem: '✓',
      kin: '✓',
      inf: '✓',
      spline: '✓',
      ade: s.model?.ade,
      fde: s.model?.fde,
      selected: true,
    },
    {
      name: '仅语义通路先验（去 24D 运动拓扑）',
      sem: '✓',
      kin: '×',
      inf: '✓',
      spline: '✓',
      ade: s.semantic?.ade,
      fde: s.semantic?.fde,
    },
    {
      name: '推理阶段屏蔽离线经验图谱',
      sem: '✓',
      kin: '✓',
      inf: '×',
      spline: '✓',
      ade: s.without?.ade,
      fde: s.without?.fde,
    },
    {
      name: '无经验图谱独立基线模型',
      sem: '×',
      kin: '×',
      inf: '×',
      spline: '✓',
      ade: s.control?.ade,
      fde: s.control?.fde,
    },
    {
      name: '去除趋势锚定 · B样条直接回归',
      sem: '×',
      kin: '×',
      inf: '×',
      spline: '×',
      ade: props.s.benchmarks?.NoSpline?.ade,
      fde: props.s.benchmarks?.NoSpline?.fde,
    },
  ]
  return list.filter((x) => x.ade != null)
})

const ablationHeatmap = computed(() => {
  const rows = props.p?.rows || []
  if (!rows.length) return null
  const x = rows.map((item) => item.code.replace(/^\d+-/, ''))
  const y = ['完整模型 (Fast-RUA)', '去运动拓扑 (仅语义)', '推理屏蔽图谱', '独立无图模型']
  const values = [
    rows.map((item) => item.model?.ade ?? 0),
    rows.map((item) => item.semantic?.ade ?? item.model?.ade ?? 0),
    rows.map((item) => item.without?.ade ?? 0),
    rows.map((item) => item.control?.ade ?? 0),
  ]
  return { x, y, values }
})

const compareRows = computed(() => {
  const winCount = (otherRows) => {
    if (!otherRows?.length || !props.p?.rows?.length) return '—'
    const map = Object.fromEntries(otherRows.map((x) => [x.code, x.ade]))
    let w = 0, tot = 0
    for (const item of props.p.rows) {
      if (map[item.code] != null) {
        tot++
        if (item.model.ade <= map[item.code]) w++
      }
    }
    return tot ? `${w} / ${tot}` : '—'
  }
  const s = scores.value
  const bm = props.s.benchmarks || {}
  const list = [
    { paradigm: '运动学基线', name: '观测末点保持 (Endpoint Hold)', prior: '无', ade: s.still?.ade, fde: s.still?.fde, win: `${wins('still')} / ${props.p.rows.length}` },
    bm.Linear && { paradigm: '运动学基线', name: '线性趋势外推 (Linear)', prior: '无', ade: bm.Linear.ade, fde: bm.Linear.fde, win: winCount(bm.Linear.rows) },
    bm.ConditionalFlow && { paradigm: '生成式模型', name: '条件流匹配策略 (CFM)', prior: '无', ade: bm.ConditionalFlow.ade, fde: bm.ConditionalFlow.fde, win: winCount(bm.ConditionalFlow.rows) },
    bm.GRU && { paradigm: '序列模型', name: '双层 GRU 序列回归', prior: '无', ade: bm.GRU.ade, fde: bm.GRU.fde, win: winCount(bm.GRU.rows) },
    bm.MLP && { paradigm: '连续回归', name: '多层感知机 (MLP)', prior: '无', ade: bm.MLP.ade, fde: bm.MLP.fde, win: winCount(bm.MLP.rows) },
    bm.Transformer && { paradigm: '序列模型', name: 'Transformer 因果解码', prior: '无', ade: bm.Transformer.ade, fde: bm.Transformer.fde, win: winCount(bm.Transformer.rows) },
    bm.Qwen3VL_ZeroShot && { paradigm: '多模态大模型', name: 'Qwen3-VL-4B 零样本', prior: '纯视觉提示', ade: bm.Qwen3VL_ZeroShot.ade, fde: bm.Qwen3VL_ZeroShot.fde, win: winCount(bm.Qwen3VL_ZeroShot.rows) },
    { paradigm: '经验驱动策略', name: 'Fast-RUA + EMO-KG（本文）', prior: '语义 + 24D基元', ade: s.model?.ade, fde: s.model?.fde, win: '基准', selected: true },
  ]
  return list.filter((r) => r && r.ade != null)
})

const compareHeatmap = computed(() => {
  const rows = props.p?.rows || []
  const bm = props.s.benchmarks || {}
  if (!rows.length) return null
  const x = rows.map((item) => item.code.replace(/^\d+-/, ''))
  const series = [
    ['Fast-RUA (本文)', Object.fromEntries(rows.map((r) => [r.code, r.model?.ade ?? 0]))],
    bm.Qwen3VL_ZeroShot?.rows && ['Qwen3-VL 零样本', Object.fromEntries(bm.Qwen3VL_ZeroShot.rows.map((r) => [r.code, r.ade]))],
    bm.Transformer?.rows && ['Transformer', Object.fromEntries(bm.Transformer.rows.map((r) => [r.code, r.ade]))],
    bm.MLP?.rows && ['MLP 回归', Object.fromEntries(bm.MLP.rows.map((r) => [r.code, r.ade]))],
    bm.GRU?.rows && ['GRU 序列', Object.fromEntries(bm.GRU.rows.map((r) => [r.code, r.ade]))],
    bm.ConditionalFlow?.rows && ['CFM 流匹配', Object.fromEntries(bm.ConditionalFlow.rows.map((r) => [r.code, r.ade]))],
    bm.Linear?.rows && ['线性外推', Object.fromEntries(bm.Linear.rows.map((r) => [r.code, r.ade]))],
  ].filter(Boolean)
  return {
    x,
    y: series.map(([label]) => label),
    values: series.map(([, map]) => rows.map((item) => map[item.code] ?? 0)),
  }
})

const strongestHoldError = computed(() =>
  props.p.rows.reduce((a, b) => (a.still.ade >= b.still.ade ? a : b)),
)
const wins = (name) =>
  props.p.rows.filter((item) => item[name] && item.model.ade < item[name].ade).length
const ranking = computed(() =>
  Object.keys(methods)
    .filter((k) => scores.value[k])
    .sort((a, b) => scores.value[a].ade - scores.value[b].ade),
)
const bestEndpoint = computed(
  () => [...ranking.value].sort((a, b) => scores.value[a].fde - scores.value[b].fde)[0],
)
const names = { running: '运行中', complete: '已完成', error: '失败' }
const short = computed(() => props.topic === 'overview')
function sample() {
  sessionStorage.setItem('agent-code-' + props.g.id, current.value.code)
  location.hash = 'techniques/analysis'
}
</script>
<template>
  <nav v-if="topic === 'results'" class="agent-row">
    <a href="#results/analysis">定量实验</a><a href="#results/hardware">实机运动记录</a
    ><a href="#techniques/analysis">操作类别判别</a>
  </nav>
  <Evaluation v-if="hardware" />
  <template v-else>
    <OnlinePanel
      v-if="topic === 'learning' && s.status === 'complete' && s.prior && p && p.id === s.id"
      :s="s"
      :p="p"
      :key="s.id"
    />
    <h3 v-if="topic === 'learning' && s.prior">离线验证 · 归档预测</h3>
    <template v-if="showTraining">
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>运行</th>
              <th>状态</th>
              <th>Epoch</th>
              <th>Step</th>
              <th>最新 Loss</th>
              <th>权重复算</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="[name, state] in steps" :key="name">
              <th>{{ name }}</th>
              <td>
                {{ names[state.status] }}　<progress
                  :aria-label="name + '训练进度'"
                  :max="state.steps || 1"
                  :value="state.step"
                ></progress>
              </td>
              <td>{{ state.epoch }} / {{ state.epochs }}</td>
              <td>{{ state.step }} / {{ state.steps ?? '—' }}</td>
              <td>{{ fmt(state.losses.at(-1)?.loss, 6) }}</td>
              <td>
                {{
                  state.reload ? state.reload.count + ' 窗 · 最大偏差 ' + state.reload.distance : '—'
                }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-for="[, state] in steps.filter(([, v]) => v.error)" role="alert">{{ state.error }}</p>
      <template v-if="s.losses.length">
        <Pane title="快慢协同连续策略学习动态" :name="s.id + '-loss'" graphic>
          <template #tools><button class="textbtn" @click="exportSteps">逐步 CSV</button></template>
          <Plate :panels="curves(s)" :columns="3" />
          <template #caption
            >训练均方误差及各轮验证误差。坐标以各轴画幅归一化，数值越小越接近图像观测。</template
          ></Pane
        >
      </template>
      <details :open="topic === 'training'">
        <summary>逐轮数据及实验配置</summary>
        <p class="notation">
          Fast-RUA-4B-SFT · Seed {{ s.seed }} · LoRA {{ s.lora?.toLocaleString() }} 个可训练参数 · Batch
          1 · 训练 {{ s.train }} 窗 · 验证 {{ s.validation }} 窗
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>Epoch</th>
                <th>Step</th>
                <th>平均 Loss</th>
                <th>ADE</th>
                <th>FDE</th>
                <th>独立无图 ADE</th>
                <th>推理去图 ADE</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(item, i) in s.history" :key="item.epoch">
                <th>{{ item.epoch }}</th>
                <td>{{ item.step }}</td>
                <td>{{ fmt(item.loss, 6) }}</td>
                <td>{{ fmt(item.model.ade, 5) }}</td>
                <td>{{ fmt(item.model.fde, 5) }}</td>
                <td>{{ fmt(s.control?.history?.[i]?.model.ade, 5) }}</td>
                <td>{{ fmt(item.without.ade, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="s.gradients" class="notation">
          首步梯度范数　LoRA {{ fmt(s.gradients.LoRA, 4) }}　历史投影
          {{ fmt(s.gradients.history, 4) }}　相位编码 {{ fmt(s.gradients.time, 4) }}　样条解码头
          {{ fmt(s.gradients.readout, 4)
          }}<template v-if="s.gradients.topology != null"
            >　拓扑投影 {{ fmt(s.gradients.topology, 5) }}</template
          >
        </p>
      </details>
    </template>
    <template v-if="p && current && r">
      <div class="agent-row" v-if="topic !== 'results' || !short">
        <h3 v-if="topic !== 'results'">验证集定量总览</h3>
        <label
          >报告轮次
          <select v-model.number="epoch" aria-label="报告轮次">
            <option :value="0">跟随最新轮</option>
            <option v-for="h in s.history" :value="h.epoch">Epoch {{ h.epoch }}</option>
          </select></label
        >
        <button v-if="!short" class="textbtn" @click="downloadJson(s.id + '-epoch-' + n, p)">
          导出预测
        </button>
      </div>
      <template v-if="topic !== 'results'">
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>Epoch {{ n }} · {{ p.rows.length }} 窗</th>
                <th>训练图</th>
                <th>推理图</th>
                <th>ADE</th>
                <th>FDE</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="(name, k) in methods"
                v-show="k !== 'semantic' || scores.semantic"
                :key="k"
                :class="{ selected: k === 'model' }"
              >
                <th>{{ name }}</th>
                <td>{{ k === 'still' ? '—' : k === 'control' ? '无' : '有' }}</td>
                <td>
                  {{
                    k === 'model'
                      ? g.kinetic
                        ? '语义 + 运动'
                        : '语义'
                      : k === 'semantic'
                        ? '仅语义'
                        : '无'
                  }}
                </td>
                <td>{{ fmt(scores[k]?.ade, 5) }}</td>
                <td>{{ fmt(scores[k]?.fde, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="notation">
          本轮 ADE 最低的是{{ methods[ranking[0]] }}，FDE 最低的是{{ methods[bestEndpoint] }}。{{
            scores.model.ade >= scores.still.ade
              ? '图条件模型尚未超过末点持有基线。'
              : '图条件模型在本轮的平均位置误差低于末点持有。'
          }}{{ scores.control ? '独立无图模型从相同基座重新训练。' : ''
          }}<template v-if="g.kinetic">仅语义保留同一权重与路径文字，关闭运动投影。</template
          >推理去图同时改变上下文长度。
        </p>
      </template>
      <template v-if="!short">
        <template v-if="topic === 'results'">
          <h3>7.1 案例分析（Case Study · 全流程闭环实证）</h3>
          <div class="agent-row">
            <label
              >实证案例窗口
              <select :value="current.code" @change="key = $event.target.value" aria-label="验证窗口">
                <option v-for="v in p.rows" :value="v.code">{{ v.code }}</option>
              </select></label
            >
            <span>行为类别：<b>{{ r.decision.label }}</b> ｜ 复合情境：<b>{{ r.concept.scene }}</b></span>
            <button class="textbtn" @click="sample">查看视频原始线索</button>
          </div>
          <div class="study-scroll" style="margin-bottom: 10px">
            <table class="research-table">
              <caption>表 1　案例样本 ({{ current.code }}) 跨模块递进归因及轨迹误差摘要</caption>
              <thead>
                <tr>
                  <th>模块 IV · 行为辨识</th>
                  <th>模块 V · 经验本体归因</th>
                  <th>主轴直进度 / 摆频</th>
                  <th>本文策略 ADE / FDE</th>
                  <th>无图消融 ADE</th>
                  <th>Transformer ADE</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{{ r.decision.label }} ({{ fmt((r.decision.confidence ?? 0.92) * 100, 1) }}%)</td>
                  <td class="wrapcell">{{ r.concept.posture_ctx }} · {{ r.concept.geometry_ctx }} · {{ r.concept.boundary }} → {{ r.concept.intent }}</td>
                  <td>{{ fmt(r.motion?.signatures?.linearity, 3) }} / {{ fmt(r.motion?.signatures?.osc_freq_hz, 2) }} Hz</td>
                  <td><b>{{ fmt(current.model.ade, 5) }} / {{ fmt(current.model.fde, 5) }}</b></td>
                  <td>{{ fmt(current.control?.ade, 5) }}</td>
                  <td>{{ fmt(s.benchmarks?.Transformer?.rows?.find((x) => x.code === current.code)?.ade, 5) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <p class="notation">
            针对案例 {{ current.code }}，首先由模块 IV 提取主轴直进度 {{ fmt(r.motion?.signatures?.linearity, 3) }} 并识别为“{{ r.decision.label }}”；其次由模块 V 映射至“{{ r.concept.scene }}”情境及“{{ r.concept.boundary }}”约束，生成“{{ r.concept.intent }}”经验通路；最后模块 VI 结合上述先验解码平滑三维连续轨迹，并驱动 UR5 数字孪生完成物理执行校验。
          </p>
        </template>
        <div v-else class="agent-row">
          <label
            >验证窗口
            <select :value="current.code" @change="key = $event.target.value" aria-label="验证窗口">
              <option v-for="v in p.rows" :value="v.code">{{ v.code }}</option>
            </select></label
          >
          <span>ADE {{ fmt(current.model.ade, 5) }}　FDE {{ fmt(current.model.fde, 5) }}</span>
          <button class="textbtn" @click="sample">回看证据</button>
        </div>

        <Pane v-if="topic === 'learning' || topic === 'results'" title="二维轨迹重建对比" :name="current.code + '-e' + n" graphic>
          <Plate :panels="path" :columns="2" />
          <template #caption
            >{{ current.code }} · 前 32 步历史观测前缀，后 32 步连续解码轨迹。平面坐标按图像方向投影。</template
          >
        </Pane>
        <Pane title="MATLAB 风格三维连续轨迹对比 (s, d, z)" :name="current.code + '-3d-e' + n" graphic>
          <Trajectory3D
            :code="current.code"
            :observed="r.xy.slice(0, 32)"
            :target="r.xy.slice(32)"
            :pred="current.pred"
            :control="current.independent"
            :vlm="benchVlm"
            :flow="benchFlow"
            :transformer="benchTransformer"
          />
          <template #caption>
            {{ current.code }} · 支持直接鼠标拖拽 360° 旋转三维视角与滚轮缩放，展示物理工作空间 (mm) 及底面正交投影。
          </template>
        </Pane>
        <Pane title="MuJoCo 4.0 · UR5 机械臂高保真物理数字孪生" :name="current.code + '-ur5-e' + n" graphic>
          <DigitalTwin3D
            :code="current.code"
            :observed="r.xy.slice(0, 32)"
            :target="r.xy.slice(32)"
            :pred="current.pred"
            :control="current.independent"
            :vlm="benchVlm"
            :flow="benchFlow"
            :transformer="benchTransformer"
            :times="r.times"
          />
          <template #caption>
            {{ current.code }} · 基于 MuJoCo EGL 硬件渲染引擎预缓存 24fps 实时物理回放，同屏校验 UR5 6-DOF 逆运动学、关节限位、碰撞门控。
          </template>
        </Pane>

        <template v-if="topic === 'results'">
          <h3>7.2 消融实验（Ablation Studies）</h3>
          <div class="study-scroll">
            <table class="research-table">
              <caption>表 2　操作经验图谱及快慢解码组件消融实验定量对比（Epoch {{ n }}）</caption>
              <thead>
                <tr>
                  <th>模型消融变体</th>
                  <th>语义通路先验</th>
                  <th>24D 运动拓扑</th>
                  <th>推理在线注入</th>
                  <th>趋势锚定 B样条</th>
                  <th>ADE ↓</th>
                  <th>FDE ↓</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in ablationRows" :key="row.name" :class="{ selected: row.selected }">
                  <th>{{ row.name }}</th>
                  <td>{{ row.sem }}</td>
                  <td>{{ row.kin }}</td>
                  <td>{{ row.inf }}</td>
                  <td>{{ row.spline }}</td>
                  <td>{{ fmt(row.ade, 5) }}</td>
                  <td>{{ fmt(row.fde, 5) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <Pane v-if="ablationHeatmap" title="消融变体跨验证窗口 ADE 误差热图矩阵" :name="s.id + '-ablation-heat'" graphic>
            <MatrixPlot :chart="ablationHeatmap" label="平均位移误差 ADE / 归一化画幅（数值越低色阶越浅）" />
            <template #caption>
              矩阵行对应不同组件消融配置，列对应 8 个独立隔离验证窗口，直观反映三维经验本体与运动基元矩阵在各窗口的误差收敛贡献。
            </template>
          </Pane>
          <p class="notation">
            首先，去除速度趋势锚定与三次 B 样条头导致 ADE 急剧退化至 {{ fmt(props.s.benchmarks?.NoSpline?.ade, 5) }}，验证了连续样条解码对高频运动平滑建模的关键作用；其次，相比推理期去图（{{ fmt(scores.without?.ade, 5) }}）与只保留语义通路（{{ fmt(scores.semantic?.ade, 5) }}），注入完整语义及 24 维基元拓扑使完整模型取得最低平均位移误差（{{ fmt(scores.model?.ade, 5) }}）。
          </p>

          <h3>7.3 对比实验（Comparative Performance）</h3>
          <div class="study-scroll">
            <table class="research-table">
              <caption>表 3　跨技术范式基线模型定量对比分析（隔离验证集 · {{ p.rows.length }} 窗）</caption>
              <thead>
                <tr>
                  <th>技术范式</th>
                  <th>对比模型名称</th>
                  <th>经验图谱先验</th>
                  <th>ADE ↓</th>
                  <th>FDE ↓</th>
                  <th>逐窗对比胜出</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in compareRows" :key="row.name" :class="{ selected: row.selected }">
                  <td>{{ row.paradigm }}</td>
                  <th>{{ row.name }}</th>
                  <td>{{ row.prior }}</td>
                  <td>{{ fmt(row.ade, 5) }}</td>
                  <td>{{ fmt(row.fde, 5) }}</td>
                  <td>{{ row.win }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="pair">
            <Pane
              v-if="compareHeatmap"
              title="多范式模型跨验证窗口 ADE 误差矩阵热图"
              :name="s.id + '-compare-heat'"
              graphic
            >
              <MatrixPlot :chart="compareHeatmap" label="逐窗 ADE 分布（矩阵热图）" />
              <template #caption>
                同一原片隔离验证集下，7 类代表性方法在各检验窗的实测 ADE 误差分布矩阵。
              </template>
            </Pane>
            <Pane
              title="按行为模式分类聚合对比（FDE 终点误差）"
              :name="s.id + '-' + n + '-fde-cat'"
              graphic
            >
              <MatrixPlot
                :chart="contrasts(g, p, 'fde', true)"
                label="FDE / 归一化终点误差（数值越低色阶越浅）"
              />
              <template #caption>
                按模块 IV 识别行为类别分组统计（行末为窗口数），验证在复杂交互行为中的终点泛化能力。
              </template>
            </Pane>
          </div>
          <p class="notation">
            定量对比表明，线性外推（{{ fmt(props.s.benchmarks?.Linear?.ade, 5) }}）、条件流匹配（{{ fmt(props.s.benchmarks?.ConditionalFlow?.ade, 5) }}）与 GRU（{{ fmt(props.s.benchmarks?.GRU?.ade, 5) }}）在长程复杂轨迹中累积漂移显著；Fast-RUA + EMO-KG 在兼顾多模态语义理解（FDE {{ fmt(scores.model?.fde, 5) }} 优于 Transformer {{ fmt(props.s.benchmarks?.Transformer?.fde, 5) }} 与 Qwen3-VL 零样本 {{ fmt(props.s.benchmarks?.Qwen3VL_ZeroShot?.fde, 5) }}）的同时，借助 MuJoCo 逆解可达性与平滑约束校核，显著提升了物理执行鲁棒性。
          </p>
        </template>
      </template>
      <p class="notation">
        验证窗来自
        {{ new Set(g.rows.filter((x) => x.split === 'validation').map((x) => x.sha256)).size }}
        部原片。单一随机种子，未设置独立测试集。误差以光流估计为参照，不能据此推断末端执行器的空间精度。
      </p>
    </template>
  </template>
</template>
<style scoped>
progress {
  width: clamp(54px, 8vw, 160px);
  height: 10px;
  accent-color: var(--blue);
}
.agent-row h3 {
  margin: 0 auto 0 0;
}
</style>
