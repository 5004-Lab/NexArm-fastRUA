<script setup>
import { contextData, sameWindow, modes, arms } from './contextStudy.js'
import { computed, ref, shallowRef } from 'vue'
import { fmt, csv } from './research.js'
import { measures, avg } from './forecast.js'
import CleaningEffect from './CleaningEffect.vue'
import Plate from './Plate.vue'
import Pane from './Pane.vue'
import MatrixPlot from './MatrixPlot.vue'
import { series } from './paper.js'
const props = defineProps({
  study: Object,
  ablation: Boolean,
  run: Object,
  qc: Object,
  epoch: Number,
})
const key = ref('ade')
const models = computed(() => (props.ablation ? props.study.ablations : props.study.all))
const chart = computed(() => ({
  x: props.study.refs.map((r, i) => 'V' + (i + 1)),
  y: models.value.map((m) => m.name),
  values: models.value.map((m) => m.windows.map((v) => v[key.value])),
}))
const metrics = [...measures, ['macro', '宏 ADE', '按原片等权的 ADE']]
const best = (k) => Math.min(...models.value.map((m) => m[k]))
const choice = ref('')
const baseline = computed(
  () =>
    models.value.slice(1).find((m) => m.name === choice.value) ||
    (props.ablation ? models.value.at(-1) : models.value[1]),
)
const audit = shallowRef(null),
  view = ref(32),
  branch = ref('trend'),
  issue = ref('')
if (!props.ablation)
  contextData('legacy')
    .then((v) => {
      audit.value = v
    })
    .catch((e) => {
      issue.value = e.message
    })
const indices = computed(() => props.study.refs.map((r) => sameWindow(audit.value, r)))
const ready = computed(() => audit.value && indices.value.every((i) => i >= 0))
const fresh = computed(() => ready.value && view.value !== 0)
const spatial = computed(() => {
  const { refs } = props.study
  const take = (k) => ({
    name: arms[k],
    tracks: indices.value.map((i) => audit.value.examples[view.value][k][i]),
  })
  const model = fresh.value ? take(view.value === 32 ? branch.value : 'real') : props.study.model
  const b = fresh.value ? take(view.value === 32 ? 'previous' : 'hold') : baseline.value
  if (!b || b === model) return []
  const panels = refs.map((r, i) => {
    const pivot = r.xy[31]
    const project = ([x, y]) => [x - pivot[0], pivot[1] - y]
    const next = (xs) => [pivot, ...xs].map(project)
    return {
      title: r.code,
      xlabel: 'Δx / W',
      ylabel: '−Δy / H',
      marker: [0, 0],
      equal: true,
      lines: [
        series('观测前缀', r.xy.slice(0, 32).map(project), 4),
        series('光流参照', next(r.xy.slice(32)), 2, { dash: '', width: 2.7 }),
        series(model.name, next(model.tracks[i]), 0, { dash: '12 4 2 4' }),
        series(b.name, next(b.tracks[i]), 1, { dash: '3 4', width: 2.7 }),
      ],
    }
  })
  for (const axis of [0, 1]) {
    const error = (m) =>
      m.tracks[0].map((_, k) => [
        k + 1,
        avg(refs.map((r, i) => Math.abs(m.tracks[i][k][axis] - r.xy[k + 32][axis]))),
      ])
    panels.push({
      title: axis ? '纵坐标绝对误差均值' : '横坐标绝对误差均值',
      xlabel: '预测步 k',
      ylabel: axis ? 'MAE / H' : 'MAE / W',
      domain: [1, 32],
      limits: [0, undefined],
      lines: [
        series(model.name, error(model), 0, { dash: '12 4 2 4' }),
        series(b.name, error(b), 1, { dash: '3 4', width: 2.7 }),
      ],
    })
  }
  return panels
})
const traces = computed(() => {
  const selected = models.value
  const folds = props.study.model.omissions
  const band = (f) => folds[0].map((_, i) => [i + 1, f(...folds.map((v) => v[i]))])
  const ribbon = folds.length ? [...band(Math.min), ...band(Math.max).reverse()] : []
  return [
    {
      ribbon,
      title: '预测时域',
      xlabel: '预测步 k',
      ylabel: '平均距离 / 归一化单位',
      lines: selected.map((m, i) =>
        series(
          m.name,
          m.windows[0].e.map((_, j) => [j + 1, avg(m.windows.map((w) => w.e[j]))]),
          i,
        ),
      ),
    },
    {
      title: '误差分布',
      xlabel: '逐点距离 / 归一化单位',
      ylabel: '累计比例 / %',
      limits: [0, 100],
      lines: selected.map((m, i) =>
        series(
          m.name,
          m.windows
            .flatMap((w) => w.e)
            .sort((a, b) => a - b)
            .map((x, j, a) => [x, (100 * (j + 1)) / a.length]),
          i,
        ),
      ),
    },
  ]
})
const out = () =>
  csv(props.ablation ? 'ablation' : 'comparison', [
    ['method', 'window', 'source', ...measures.map(([k]) => k)],
    ...models.value.flatMap((m) =>
      m.windows.map((w, i) => [
        m.name,
        props.study.refs[i].code,
        props.study.refs[i].sha256,
        ...measures.map(([k]) => w[k]),
      ]),
    ),
  ])
</script>
<template>
  <section class="prose trials">
    <h2>{{ ablation ? '6.2　消融实验' : '6.3　对比实验' }}</h2>
    <p v-if="ablation">
      固定第 {{ epoch }} 轮策略，{{
        models.some((m) => m.name === '屏蔽运动编码')
          ? '先移除运动属性，再屏蔽完整图输入，分别考察数值编码和全部经验信息的作用。'
          : '屏蔽完整图输入，考察模型对经验信息的依赖。'
      }}独立无图重训用于评价改变训练条件后的预测收益。
    </p>
    <p v-else>
      在相同的
      {{ study.refs.length }}
      个验证窗口上，将图条件策略同已有的
      {{ models.length - 1 }}
      种对照方法比较。基线按该版本保存的预测计算，切换训练轮次只更新本文策略。各方法可用的输入及训练预算不同。表内排序描述预测误差，不单独归因于某一种结构。
    </p>
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          表
          {{
            ablation ? '7a' : '8'
          }}　{{
            ablation ? '图信息消融' : '跨模型预测比较'
          }}　各误差越低越好，粗体标出列最小值
        </caption>
        <thead>
          <tr>
            <th>方法</th>
            <th>{{ ablation ? '干预方式' : '输入' }}</th>
            <th v-for="[k, h, help] in metrics" :title="help">{{ h }}</th>
            <th>{{ ablation ? 'ΔADE' : '优于本文 / 窗' }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in models">
            <th>{{ m.name }}</th>
            <td>{{ m.type }}</td>
            <td v-for="[k] in metrics" :class="{ opt: m[k] === best(k) }">{{ fmt(m[k], 4) }}</td>
            <td>
              {{
                m === study.model
                  ? '—'
                  : ablation
                    ? fmt(m.diff, 5)
                    : m.wins + ' / ' + study.refs.length
              }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-if="ablation && models.length > 1">
      相对完整策略，<span v-for="m in models.slice(1)" :key="m.name"
        >{{ m.name }}使 ADE {{ m.diff >= 0 ? '增加' : '减少' }}
        {{ fmt(Math.abs(m.diff), 5) }}。</span
      >{{
        models.slice(1).some((m) => m.fde < study.model.fde)
          ? '部分干预降低了末点误差，无法据此认定完整模型更优。'
          : '这些干预均未降低末点误差。'
      }}
      ΔADE 定义为变体减完整模型。
    </p>
    <p v-else-if="!ablation">
      {{ study.best.name }}的窗口平均 ADE 最小，为 {{ fmt(study.best.ade, 5) }}。按原片等权后，{{
        [...models].sort((a, b) => a.macro - b.macro)[0].name
      }}取得最低宏 ADE。各列使用归一化图像坐标，Δv 的单位为归一化位移每步。
    </p>
    <Pane
      v-if="!ablation && spatial.length"
      title="留出片段的操作轨迹预测"
      :name="'held-out-' + baseline.name"
      graphic
    >
      <div class="agent-row">
        <label v-if="ready"
          >对照方式
          <select v-model.number="view" aria-label="多窗预测方式">
            <option v-for="k in [1, 4, 32]" :key="k" :value="k">{{ modes[k] }}</option>
            <option :value="0">原轮次曲线</option>
          </select></label
        >
        <label v-if="ready && view === 32"
          >整段模型
          <select v-model="branch" aria-label="整段模型">
            <option v-for="k in ['real', 'detail', 'trend', 'multiscale']" :key="k" :value="k">
              {{ arms[k] }}
            </option>
          </select></label
        >
        <a v-if="ready" href="#results/context/legacy">逐帧核对</a>
        <span v-if="issue">{{ issue }}</span>
        <label v-if="!fresh"
          >参照方法
          <select v-model="choice" aria-label="轨迹对照方法">
            <option value="">末点保持</option>
            <option v-for="m in models.slice(2)" :key="m.name" :value="m.name">{{ m.name }}</option>
          </select>
        </label>
      </div>
      <p v-if="fresh">6.9 情境模型 · 种子 42　{{ modes[view] }}。上方表格保留历史训练轮次。</p>
      <Plate :panels="spatial" :columns="3" />
      <template #caption
        >各窗以第 32 点为原点，纵轴向上。灰线为前缀，黑线为光流参照。{{
          fresh
            ? view === 32
              ? '新版与原第 8 轮各预测整段。'
              : '新版及末点保持均每 ' + view + ' 点更新，属于滚动预测。'
            : baseline.name === '末点保持'
              ? '末点保持在各窗均为原点。'
              : ''
        }}末两图分别给出所有窗口在横、纵方向上的逐步平均绝对误差。W、H 为图像宽、高。</template
      >
    </Pane>
    <div class="agent-row">
      <label
        >热图指标
        <select v-model="key">
          <option v-for="[k, name] in measures" :value="k">{{ name }}</option>
        </select></label
      ><button class="textbtn" @click="out">导出逐窗指标 CSV</button>
    </div>
    <Pane title="逐窗误差分布" :name="(ablation ? 'ablation' : 'comparison') + key" graphic>
      <MatrixPlot :chart="chart" :label="key.toUpperCase()" :decimals="ablation ? 5 : 4" />
      <template #caption
        >{{ measures.find((x) => x[0] === key)[2] }}。列按验证清单顺序排列。<span
          v-for="(v, i) in study.refs"
        >
          V{{ i + 1 }} · {{ v.code }}　</span
        ></template
      >
    </Pane>
    <Pane
      title="逐步误差"
      :name="ablation ? 'ablation-distribution' : 'baseline-distribution'"
      graphic
    >
      <Plate :panels="traces" :columns="2" />
      <template #caption
        ><span v-if="study.groups.length > 1"
          >阴影为完整模型逐部移除验证原片后，各步平均误差的最小至最大范围。仅改变汇总样本，模型权重不变。</span
        >左图按预测步对片段取平均，右图合并所有逐点距离。{{
          ablation ? '各变体使用相同窗口。' : '展示该版本全部对照方法的逐步误差和累计分布。'
        }}</template
      ></Pane
    >
    <details>
      <summary>评价指标定义</summary>
      <p>
        <a href="https://ieeexplore.ieee.org/abstract/document/10974234">机器人示范轨迹比较</a
        >采用动态时间规整和离散 Fréchet 距离。DTW 累加沿途的偏差，dF
        反映最佳保序匹配中最大的局部偏差。
      </p>
      <p>
        参照<a
          href="https://www.nature.com/articles/s41467-026-75091-9"
          target="_blank"
          rel="noopener"
          >轨迹预测评价</a
        >报告平均和末点位移误差。形状比较采用<a
          href="https://arxiv.org/abs/1703.01541"
          target="_blank"
          rel="noopener"
          >动态时间规整</a
        >中的最小代价递推。
      </p>
      <p v-for="[k, h, n] in metrics">
        <b>{{ h }}　</b>{{ n }}。{{ k === 'dtw' ? '仅用于评价，对齐过程不参与模型输入。' : '' }}
      </p>
    </details>
    <CleaningEffect v-if="ablation && qc" :study="study" :qc="qc" :run="run" :epoch="epoch" />
  </section>
</template>
