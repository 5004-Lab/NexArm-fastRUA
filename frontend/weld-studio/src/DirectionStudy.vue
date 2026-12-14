<script setup>
import { computed } from 'vue'
import { diagnose } from './direction.js'
import { fmt, csv, downloadJson } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({
  head: Object,
  study: Object,
  p: Object,
  index: Number,
})
const d = computed(() => diagnose(props.head, props.study.refs, props.p))
const rows = [
  ['base', '原始图条件策略'],
  ['control', '原始无图重训'],
  ['masked', '原策略推理去图'],
  ['hold', '末点保持'],
  ['single', '单切点校正'],
  ['geometry', '仅运动历史'],
  ['noGraph', '校正后独立无图'],
  ['noLinks', '校正头不加图正则'],
  ['linked', '校正头强制图正则'],
  ['noPrior', '校正后屏蔽主干图输入'],
  ['selected', '方向校正策略'],
]
const delta = (a, b) => (a > 0 ? fmt((b / a - 1) * 100, 2) + '%' : '—')
const wins = (k) => d.value.selected.rows.filter((r, i) => r[k] < d.value.base.rows[i][k]).length
const active = computed(() => d.value.selected.rows.filter((r) => r.gate > 0).length)
const panels = computed(() => {
  const i = props.index
  const r = props.study.refs[i]
  const plots = [
    ['光流参照', r.xy.slice(32), 2],
    ['原策略', d.value.base.rows[i].pred, 1],
    ['方向校正', d.value.selected.rows[i].pred, 0],
  ]
  return [
    {
      title: '后段轨迹 · ' + r.code,
      xlabel: 'x / W',
      ylabel: '1 − y / H',
      equal: true,
      lines: plots.map(([name, xy, j]) =>
        series(
          name,
          [r.xy[31], ...xy].map(([x, y]) => [x, 1 - y]),
          j,
          { dots: true, r: 1.4 },
        ),
      ),
    },
    {
      title: '全体窗口的逐步误差',
      xlabel: '预测步 k',
      ylabel: '平均位移误差',
      integer: true,
      lines: [
        ['base', '原策略', 1],
        ['selected', '方向校正', 0],
        ['hold', '末点保持', 4],
      ].map(([key, name, j]) =>
        series(
          name,
          Array.from({ length: 32 }, (_, t) => [
            t + 1,
            d.value[key].rows.reduce((z, v) => z + v.e[t], 0) / props.study.refs.length,
          ]),
          j,
        ),
      ),
    },
  ]
})
function exportRows() {
  csv(props.p.id + '-e' + props.p.epoch + '-correction', [
    [
      'id',
      'epoch',
      'method',
      'code',
      'source',
      'ADE',
      'FDE',
      'delta',
      'travel',
      'observed_travel',
      'gate',
      'dx',
      'dy',
    ],
    ...rows.flatMap(([k, label]) =>
      d.value[k].rows.map((r) => [
        props.p.id,
        props.p.epoch,
        label,
        r.code,
        r.origin,
        r.ade,
        r.fde,
        r.delta,
        r.travel,
        r.refTravel,
        r.gate ?? '',
        ...r.end,
      ]),
    ),
  ])
}
</script>
<template>
  <section v-if="d" class="prose">
    <h2>6.4　方向校正实验</h2>
    <p>
      冻结原策略，用 {{ head.sources }} 部训练原片的
      {{ head.train }} 个窗口拟合方向分支。在训练集内逐部留出原片，按 0.8 ADE + 0.2 FDE
      选择时间切片和正则系数。内层选择沿用已构建的训练图。外层复用已有验证集，属于探索性分析。
    </p>
    <p>
      <b>第 {{ p.epoch }} 轮</b>　校正后 ADE 相对原策略变化
      {{ delta(d.base.ade, d.selected.ade) }}，FDE 变化
      {{ delta(d.base.fde, d.selected.fde) }}。分别有 {{ wins('ade') }} 和
      {{ wins('fde') }} 个窗口误差降低，共 {{ study.refs.length }} 个窗口。
    </p>
    <div class="agent-row">
      <span
        >{{ head.selected.method === 'rolling' ? '每窗 17 个切点' : '每窗 1 个切点' }}　岭系数
        {{ head.selected.ridge }}　图正则系数 {{ head.selected.graph }}</span
      >
      <button class="textbtn" @click="exportRows">逐窗 CSV</button>
      <button class="textbtn" @click="downloadJson(p.id + '-direction', head)">训练折及权重</button>
    </div>
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          解码消融　各轴按画幅归一化，误差越低越好
        </caption>
        <thead>
          <tr>
            <th>设置</th>
            <th>ADE</th>
            <th>FDE</th>
            <th>原片等权 ADE</th>
            <th>增量误差</th>
            <th>同向窗数</th>
            <th>行程比</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="[k, label] in rows" :key="k" :class="{ highlight: k === 'selected' }">
            <th>{{ label }}</th>
            <td v-for="v in ['ade', 'fde', 'macro', 'delta']" :key="v">
              {{ fmt(d[k][v], 6) }}
            </td>
            <td>{{ d[k].count }} / {{ study.refs.length }}</td>
            <td>{{ fmt((100 * d[k].travel) / d[k].refTravel, 1) }}%</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      终点位移和参照位移的内积为正时计为同向。行程比为预测总行程除以光流总行程。该比值过低时，位置误差下降也可能伴随摆动幅度损失。
    </p>
    <p>
      主干在 {{ active }} 个窗口中获得正权重。{{
        head.selected.graph === 0
          ? '训练折选择了零图正则，校正头本身没有利用图关系。'
          : '方向分支利用跨原片共享的语义邻居和可用的状态转移属性。'
      }}独立无图对照使用无图重训的主干和不加图正则的方向分支。仅运动历史对照同时去掉视觉语言主干和图信息。
    </p>
    <Pane title="方向校正的轨迹响应" :name="p.id + '-direction-' + p.epoch + '-' + index" graphic>
      <Plate :panels="panels" :columns="2" />
      <template #caption
        >左图采用当前片段，右图汇总本轮所有留出窗口。重合部分可查阅下表。</template
      ></Pane
    >
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          逐窗误差和主干权重
        </caption>
        <thead>
          <tr>
            <th>窗口</th>
            <th>原始 ADE</th>
            <th>校正 ADE</th>
            <th>原始 FDE</th>
            <th>校正 FDE</th>
            <th>主干权重</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(r, i) in d.selected.rows" :key="r.code" :class="{ highlight: i === index }">
            <th>{{ r.code }}</th>
            <td>{{ fmt(d.base.rows[i].ade, 5) }}</td>
            <td>{{ fmt(r.ade, 5) }}</td>
            <td>{{ fmt(d.base.rows[i].fde, 5) }}</td>
            <td>{{ fmt(r.fde, 5) }}</td>
            <td>{{ fmt(r.gate, 4) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
