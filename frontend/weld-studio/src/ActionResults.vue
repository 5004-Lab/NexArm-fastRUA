<script setup>
import { computed, ref, watch, onUnmounted, defineAsyncComponent } from 'vue'
import { csv, fmt, downloadJson, url } from './research.js'
import { curves, predictionPanels, methods } from './agentStudy.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import OnlinePanel from './OnlinePanel.vue'
import MatrixPlot from './MatrixPlot.vue'
import Trajectory3D from './Trajectory3D.vue'
const DigitalTwin3D = defineAsyncComponent(() => import('./DigitalTwin3D.vue'))
import { compare, measures } from './forecast.js'
import ContextPaths from './ContextPaths.vue'
import { contextData, sameWindow } from './contextStudy.js'
import TrialTable from './TrialTable.vue'
import DirectionStudy from './DirectionStudy.vue'
import { decode, fetchHead } from './direction.js'
import ExperimentIndex from './ExperimentIndex.vue'
const emit = defineEmits(['chooseRun'])
import { localGraph } from './agentStudy.js'
import ForceGraph from './ForceGraph.vue'

const props = defineProps({ topic: String, s: Object, g: Object, p: Object })
const epoch = defineModel('epoch', { type: Number })
const key = ref(sessionStorage.getItem('agent-code-' + props.g.id) || '07-0246-001'),
  hash = ref(location.hash)
watch(
  () => props.g.id,
  (id) => {
    key.value = sessionStorage.getItem('agent-code-' + id) || '07-0246-001'
  },
)
const update = () => (hash.value = location.hash)
window.addEventListener('hashchange', update)
onUnmounted(() => window.removeEventListener('hashchange', update))
const head = ref(null),
  headError = ref(''),
  corrected = ref(false)
watch(
  () => [props.s.id, props.s.status, props.s.graph].join(),
  async (_, previous, clean) => {
    const s = props.s
    let stale = false
    clean(() => {
      stale = true
    })
    head.value = null
    headError.value = ''
    corrected.value = false
    try {
      const model = await fetchHead(s)
      if (!stale) head.value = model
    } catch (e) {
      if (!stale) headError.value = e.message
    }
  },
  { immediate: true },
)
const experiment = computed(() => props.topic === 'results')
const tab = computed(() => {
  const section = hash.value.split('/')[1]
  return ['case', 'ablation', 'comparison', 'direction'].includes(section) ? section : 'all'
})
const showAll = computed(() => experiment.value && tab.value === 'all')
const caseModels = computed(() =>
  study.value ? [...new Set([...study.value.ablations, ...study.value.all])] : [],
)

const study = computed(() => compare(props.g, props.p, props.s))
const current = computed(() => props.p?.rows.find((x) => x.code === key.value) || props.p?.rows[0])
const r = computed(() => props.g.rows.find((x) => x.code === current.value?.code))
const audit = ref(null),
  original = ref(false),
  loadIssue = ref('')
watch(
  experiment,
  async (active) => {
    if (active)
      try {
        audit.value = await contextData('legacy')
      } catch (err) {
        loadIssue.value = err.message
      }
  },
  { immediate: true },
)
const auditIndex = computed(() =>
  r.value && experiment.value ? sameWindow(audit.value, r.value) : -1,
)
const n = computed(() => props.p?.epoch)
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
const activeRow = computed(() => {
  if (experiment.value || !head.value || !corrected.value) return current.value
  const prefix = r.value.xy.slice(0, 32)
  return {
    code: current.value.code,
    ...decode(head.value, 'selected', prefix, current.value.pred),
    independent: current.value.independent
      ? decode(head.value, 'plain', prefix, current.value.independent).pred
      : undefined,
  }
})
const path = computed(() => predictionPanels(r.value, activeRow.value))
const benchOf = (name) =>
  props.s.benchmarks?.[name]?.rows?.find((x) => x.code === current.value?.code)?.pred
const benchTransformer = computed(() => benchOf('Transformer'))
const benchVlm = computed(() => benchOf('Qwen3VL_ZeroShot'))
const benchFlow = computed(() => benchOf('ConditionalFlow'))

const names = { running: '运行中', complete: '已完成', error: '失败' }
const caseGraph = computed(() => localGraph(props.g, r.value))
const selectedIndex = computed(() => props.p.rows.indexOf(current.value))
const twin = computed(() => ({
  code: r.value.code,
  times: r.value.times,
  observed: r.value.xy.slice(0, 32),
  target: r.value.xy.slice(32),
  pred: activeRow.value.pred,
  control: activeRow.value.independent,
  vlm: benchVlm.value,
  flow: benchFlow.value,
  transformer: benchTransformer.value,
}))
function changeCase(e) {
  key.value = typeof e === 'string' ? e : e.target.value
  sessionStorage.setItem('agent-code-' + props.g.id, key.value)
}
function remember() {
  sessionStorage.setItem('agent-code-' + props.g.id, r.value.code)
}
function sample() {
  sessionStorage.setItem('agent-code-' + props.g.id, current.value.code)
  location.hash = 'techniques/analysis'
}
</script>
<template>
  <nav v-if="experiment" class="trial-tabs">
    <a
      v-for="[id, h] in [
        ['all', '全部实验'],
        ['case', '6.1　案例分析'],
        ['ablation', '6.2　消融实验'],
        ['comparison', '6.3　对比实验'],
        ['direction', '6.4　方向校正实验'],
        ['retrieval', '6.5　经验检索实验'],
        ['corpus', '6.6　教学视频独立评估'],
        ['phase', '6.7　相位对齐实验'],
        ['stage', '6.8　动作阶段预测实验'],
        ['context', '6.9　情境驱动的经验选择'],
      ]"
      :href="id === 'all' ? '#results' : '#results/' + id"
      :aria-current="tab === id || (id === 'case' && tab === 'analysis') ? 'page' : null"
      >{{ h }}</a
    >
  </nav>
  <ExperimentIndex v-if="showAll" :s="s" :g="g" @select="emit('chooseRun', $event)" />
  <template v-if="topic === 'training'">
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
    <p v-for="[, state] in steps.filter(([, v]) => v.error)" role="alert">
      {{ state.error }}
    </p>
    <template v-if="s.losses.length">
      <Pane title="策略收敛曲线" :name="s.id + '-loss'" graphic>
        <template #tools><button class="textbtn" @click="exportSteps">逐步 CSV</button></template>
        <Plate :panels="curves(s)" :columns="3" />
        <template #caption
          >训练复合损失及各轮验证误差。坐标以各轴画幅归一化，数值越小越接近图像观测。</template
        ></Pane
      >
    </template>
    <details>
      <summary>逐轮数据及实验配置</summary>
      <p class="notation">
        Fast-RUA-4B-SFT · Seed {{ s.seed }} · LoRA {{ s.lora?.toLocaleString() }} 个可训练参数 ·
        Batch 1 · 训练 {{ s.train }} 窗 · 验证 {{ s.validation }} 窗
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

  <template v-else-if="p && current && r">
    <div class="agent-row">
      <label
        >训练轮次
        <select v-model.number="epoch" aria-label="报告轮次">
          <option :value="0">最新 · {{ s.epoch }}</option>
          <option v-for="h in s.history" :value="h.epoch">{{ h.epoch }}</option>
        </select></label
      >
      <label v-if="!experiment || !['comparison', 'ablation'].includes(tab)"
        >验证片段
        <select aria-label="案例片段" :value="current.code" @change="changeCase">
          <option v-for="v in p.rows" :value="v.code">{{ v.code }}</option>
        </select></label
      >
      <label v-if="!experiment && head"
        ><input type="checkbox" v-model="corrected" /> 方向校正</label
      >
      <button
        v-if="!experiment && corrected && head"
        class="textbtn"
        @click="downloadJson(s.id + '-e' + n + '-direction-' + r.code, activeRow)"
      >
        导出校正轨迹
      </button>
      <button class="textbtn" @click="downloadJson(s.id + '-e' + n, p)">导出原始预测</button>
    </div>
    <p v-if="!study" role="status">预测窗口不完整或分组不独立，当前版本不汇总。</p>
    <template v-else-if="experiment && tab === 'direction'">
      <DirectionStudy v-if="head" :head="head" :study="study" :p="p" :index="selectedIndex" />
      <p v-else role="status">
        {{ headError || '正在匹配训练版本，方向分支仅用于已拟合的实验。' }}
      </p>
    </template>
    <TrialTable
      :run="s"
      :qc="g.cleaning"
      :epoch="n"
      v-else-if="experiment && ['ablation', 'comparison'].includes(tab)"
      :study="study"
      :ablation="tab === 'ablation'"
      :key="tab"
    />
    <template v-else>
      <section v-if="experiment" class="prose">
        <h2>6.1　案例分析</h2>
        <p>
          在第 {{ n }} 轮的
          {{ study.refs.length }}
          个留出窗口中，用同一组图像坐标比较后续位置。选择片段编号可查阅其操作证据、经验关系和全部预测误差。
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <caption>
              留出样本的逐窗评价　图谱条件策略
            </caption>
            <thead>
              <tr>
                <th>片段</th>
                <th>操作模式</th>
                <th v-for="[k, label, hint] in measures" :key="k" :title="hint">
                  {{ label }}
                </th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="(item, i) in study.refs"
                :key="item.code"
                :class="{ highlight: item.code === r.code }"
              >
                <th>
                  <button
                    class="textbtn"
                    :aria-pressed="item.code === r.code"
                    @click="changeCase(item.code)"
                  >
                    {{ item.code }}
                  </button>
                </th>
                <td>{{ item.decision.label }}</td>
                <td v-for="[k] in measures" :key="k">
                  {{ fmt(study.model.windows[i][k], 5) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div class="case-video">
          <video
            :key="r.code"
            controls
            muted
            playsinline
            preload="metadata"
            :src="url('video', { id: r.video }) + '#t=' + r.times[0] + ',' + r.times[63]"
          ></video>
          <div>
            <h3>示范片段　{{ r.code }}</h3>
            <p>
              该片段覆盖原片 {{ fmt(r.times[0]) }}–{{ fmt(r.times[63]) }} s。系统将操作识别为<b>{{
                r.decision.label
              }}</b
              >。{{ r.decision.reason }}。
            </p>
            <blockquote v-if="r.quote">
              “{{ r.quote.text }}”　{{ fmt(r.quote.start) }} s ·
              {{ r.quote.source === 'captions' ? '字幕' : '转写' }}
            </blockquote>
            <p>
              图谱把“{{ r.concept.scene }}”下的“{{ r.concept.move }}”解释为“{{
                r.concept.intent
              }}”。这是模型归纳的候选解释。验证样本自身的解释未写入训练图。
            </p>
            <button class="textbtn" @click="sample">查看该片段的判别证据</button>
          </div>
        </div>
        <h3>示范中的运动规律</h3>
        <p v-if="r.motion?.signatures">
          在 {{ fmt(r.motion.duration, 2) }} s 内，交互点平均速率为每秒
          {{ fmt(r.motion.speed.reduce((a, b) => a + b, 0) / r.motion.speed.length, 4) }}
          个图像对角线长度，横向幅度为
          {{ fmt(r.motion.signatures.lateral_amp, 4) }}
          个图像对角线长度，往复频率为
          {{ fmt(r.motion.signatures.osc_freq_hz, 2) }} Hz，驻留占比为
          {{
            fmt(r.motion.signatures.dwell_ratio * 100, 1)
          }}%。下图将这些观测所在片段关联到情境、动作及意图假设。
        </p>
        <div>
          <ForceGraph :graph="caseGraph" title="案例的经验关系" />
        </div>
        <h3>先导模型整段预测</h3>
        <p>
          以图像和前 32 点为观测，预测后 32 点。该窗的图条件 ADE 为
          {{ fmt(current.model.ade, 5) }}，推理去图后为 {{ fmt(current.without.ade, 5) }}。{{
            current.model.ade < current.without.ade
              ? '保留图信息时整段预测更接近光流观测。'
              : '该片段没有呈现图输入带来的整段误差改善。'
          }}
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>方案</th>
                <th v-for="[k, h] in measures">{{ h }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="m in caseModels" :key="m.name">
                <th>{{ m.name }}</th>
                <td v-for="[k] in measures">
                  {{ fmt(m.windows[selectedIndex][k], 5) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
      <Pane v-if="!experiment" title="UR5e 数字孪生" :name="current.code + '-sim'">
        <DigitalTwin3D :key="s.id + '-' + n + '-' + corrected" v-bind="twin" />
        <template #caption
          >关节序列由 MuJoCo 逆解后插值，步长 60
          ms。工件映射使用完整观测定向，仅用于离线仿真，不代表真实空间精度。</template
        >
      </Pane>
      <div class="agent-row" v-if="auditIndex >= 0">
        <label><input type="checkbox" v-model="original" /> 查看原轮次曲线</label>
        <a href="#results/intent/legacy">意图预测 · 逐帧核对</a>
        <a href="#results/context">情境选择实验 · 全部测试窗</a>
      </div>
      <p v-if="loadIssue && experiment" role="status">{{ loadIssue }}</p>
      <ContextPaths v-if="auditIndex >= 0 && !original" :data="audit" :index="auditIndex" legacy />
      <template v-else>
        <Pane title="图像平面续写" :name="current.code + '-forecast'" graphic>
          <Plate :panels="path" :columns="2" />
          <template #caption
            >{{ !experiment && corrected ? '方向校正 · ' : '' }}{{ r.code }} ·
            以图像宽、高分别归一化。预测误差相对原片光流轨迹计算。</template
          >
        </Pane>
        <Pane title="操作轨迹的时空分布" :name="current.code + '-phase'" graphic>
          <Trajectory3D v-bind="twin" />
          <template #caption
            >第三轴可切换归一化时间和片段秒数。旋转视角可区分投影重合但发生时刻不同的轨迹点。</template
          >
        </Pane>
      </template>
      <a v-if="experiment" href="#learning" @click="remember">在数字孪生中查看该片段</a>
      <details v-else-if="s.status === 'complete' && s.prior && p.id === s.id">
        <summary>在线推理</summary>
        <OnlinePanel :s="s" :p="p" :head="corrected ? head : null" :key="s.id + '-' + corrected" />
      </details>
      <template v-if="showAll">
        <TrialTable
          v-for="ab in [true, false]"
          :key="String(ab) + s.id"
          :run="s"
          :qc="g.cleaning"
          :epoch="n"
          :study="study"
          :ablation="ab"
        />
        <DirectionStudy v-if="head" :head="head" :study="study" :p="p" :index="selectedIndex" />
      </template>
    </template>
  </template>
  <p v-else>正在读取该轮的预测记录。</p>
</template>
