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
const showTraining = computed(() => ['training', 'results', 'generation'].includes(props.topic))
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

const benchRows = computed(() => {
  const list = [
    ['经验先验快慢协同解码（本文完整方法）', '完整系统', scores.value.model?.ade, scores.value.model?.fde, '语义 + 基元拓扑'],
    ['消融 · 推理阶段屏蔽经验图谱', '消融实验', scores.value.without?.ade, scores.value.without?.fde, '推理屏蔽'],
    ['消融 · 仅保留语义路径（去运动基元）', '消融实验', scores.value.semantic?.ade, scores.value.semantic?.fde, '仅语义'],
    ['消融 · 无经验图谱独立策略', '消融实验', scores.value.control?.ade, scores.value.control?.fde, '无'],
  ]
  if (props.s.benchmarks) {
    for (const [k, cat, label] of [
      ['NoSpline', '消融实验', '消融 · 去除趋势锚定与样条残差（直接回归）'],
      ['ConditionalFlow', '轨迹生成模型', '生成模型 · 条件流匹配策略 (Conditional Flow Matching)'],
      ['Transformer', '轨迹生成模型', '序列模型 · Transformer 因果轨迹生成'],
      ['MLP', '轨迹生成模型', '连续回归 · 多层感知机轨迹预测 (MLP)'],
      ['GRU', '轨迹生成模型', '序列模型 · 双层 GRU 编码-解码预测'],
      ['Qwen3VL_ZeroShot', '大模型基线', '多模态大模型 · Qwen3-VL-4B 零样本轨迹生成'],
      ['Linear', '运动学基线', '传统基线 · 线性速度趋势外推'],
    ]) {
      if (props.s.benchmarks[k]) {
        list.push([label, cat, props.s.benchmarks[k].ade, props.s.benchmarks[k].fde, '无'])
      }
    }
  }
  list.push(['传统基线 · 观测末点保持', '运动学基线', scores.value.still?.ade, scores.value.still?.fde, '无'])
  return list.filter((row) => row[2] != null)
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
      <div class="agent-row">
        <h3>验证集表现</h3>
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
      <p class="notation" v-if="!short">
        逐窗比较中，图条件 ADE 低于末点持有的有 {{ wins('still') }} / {{ p.rows.length }} 窗<template
          v-if="p.rows.every((x) => x.control)"
          >，低于独立无图的有 {{ wins('control') }} / {{ p.rows.length }} 窗</template
        >。持有误差最大的窗口
        <button class="textbtn" @click="key = strongestHoldError.code">
          {{ strongestHoldError.code }}
        </button>
        中，持有 ADE 为 {{ fmt(strongestHoldError.still.ade, 5) }}，图条件为
        {{ fmt(strongestHoldError.model.ade, 5) }}。少数大幅运动可影响总体均值。
      </p>
      <template v-if="!short">
        <div class="agent-row">
          <label
            >验证窗口
            <select :value="current.code" @change="key = $event.target.value" aria-label="验证窗口">
              <option v-for="v in p.rows" :value="v.code">{{ v.code }}</option>
            </select></label
          >
          <span>ADE {{ fmt(current.model.ade, 5) }}　FDE {{ fmt(current.model.fde, 5) }}</span>
          <button class="textbtn" @click="sample">回看证据</button>
        </div>
        <Pane title="后段轨迹重建" :name="current.code + '-e' + n" graphic>
          <Plate :panels="path" :columns="2" />
          <template #caption
            >{{ current.code }} · 观测前 32 点，预测后 32
            点。平面图按图像方向显示，时序图保留原片时间。</template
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
            {{ current.code }} · 学术三维坐标盒与底面正交投影对比，支持切换物理工作空间 (mm) 与归一化时空相位流形，支持 SVG 矢量图与 600 DPI PNG 导出。
          </template>
        </Pane>
        <Pane title="MuJoCo 4.0 · UR5 机械臂与末端工具高保真数字孪生" :name="current.code + '-ur5-e' + n" graphic>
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
            {{ current.code }} · 接入服务器端 MuJoCo 硬件物理仿真引擎（UR5 六自由度机械臂 + 末端操作工具 + 多种三维物理工件），在三维空间同屏渲染并物理执行各方法生成轨迹，实时校核逆运动学可达性、关节限位、碰撞门控与六维腕力传感。
          </template>
        </Pane>
        <div v-if="['results', 'learning', 'generation'].includes(topic) && benchRows.length" class="study-scroll" style="margin-top: 12px">
          <h3>消融实验与多模型对比（轨迹生成模型 & 多模态大模型）</h3>
          <table class="research-table">
            <thead>
              <tr>
                <th>实验方法</th>
                <th>对比组别</th>
                <th>经验本体先验</th>
                <th>ADE ↓</th>
                <th>FDE ↓</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="([name, cat, ade, fde, infG], idx) in benchRows" :key="name" :class="{ selected: idx === 0 }">
                <th>{{ name }}</th>
                <td>{{ cat }}</td>
                <td>{{ infG }}</td>
                <td>{{ fmt(ade, 5) }}</td>
                <td>{{ fmt(fde, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <template v-if="topic === 'results'">
          <div v-for="group in [false, true]" class="pair">
            <Pane
              v-for="metric in ['ade', 'fde']"
              :title="(group ? '逐类别' : '逐窗') + ' · ' + metric.toUpperCase()"
              :name="s.id + '-' + n + '-' + metric + '-' + group"
              graphic
            >
              <MatrixPlot
                :chart="contrasts(g, p, metric, group)"
                :label="metric.toUpperCase() + ' / 归一化距离'"
                bars
              />
              <template #caption>{{
                group
                  ? '按模型类别分组，行末为窗口数。仅展示验证集中出现的类别。'
                  : '验证窗口按原片与片段编号排列。'
              }}</template>
            </Pane>
          </div>
        </template>
        <details :open="topic === 'results'">
          <summary>逐窗误差</summary>
          <div class="study-scroll">
            <table class="research-table">
              <thead>
                <tr>
                  <th>窗口</th>
                  <th>ADE</th>
                  <th>FDE</th>
                  <th>独立无图 ADE</th>
                  <th>推理去图 ADE</th>
                  <th>持有 ADE</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="item in p.rows" :class="{ selected: item.code === current.code }">
                  <td>
                    <button class="textbtn" @click="key = item.code">{{ item.code }}</button>
                  </td>
                  <td>{{ fmt(item.model.ade, 5) }}</td>
                  <td>{{ fmt(item.model.fde, 5) }}</td>
                  <td>{{ fmt(item.control?.ade, 5) }}</td>
                  <td>{{ fmt(item.without.ade, 5) }}</td>
                  <td>{{ fmt(item.still.ade, 5) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </details>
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
