<script setup>
import { computed } from 'vue'
import { metrics, mean, summarise, compare, phaseSubsets } from './retrieval.js'
import { fmt } from './research.js'
const props = defineProps({ study: Object, macro: Boolean })
const summary = computed(() => {
  const d = props.study
  return Object.fromEntries(
    ['metrics', 'previous', 'noRotation'].map((key) => [key, summarise(d, props.macro, key).real]),
  )
})
function gain(k) {
  const g = compare(summary.value.metrics[k], summary.value.noRotation[k]).gain
  return g === null ? '—' : (g > 0 ? '+' : '') + fmt(g, 2) + '%'
}
const groups = computed(() => phaseSubsets(props.study, props.macro))
const biases = computed(() => {
  const d = props.study
  const rows = d.runs.filter((r) => r.arm === 'real')
  const pool = (values) => {
    if (!props.macro) return mean(values)
    const group = new Map()
    for (const [i, r] of d.references.entries()) {
      if (!group.has(r.source)) group.set(r.source, [])
      group.get(r.source).push(values[i])
    }
    return mean([...group.values()].map(mean))
  }
  return ['amplitude', 'frequency', 'dwell'].map((k) => {
    const ref = pool(d.references.map((x) => x.style[k]))
    const values = ['prior', 'without', 'current'].map((a) =>
      mean(
        rows.map((r) => pool(r.rows.map((x) => (a === 'current' ? x.style : x.comparison[a])[k]))),
      ),
    )
    return { title: metrics[k][0], ref, values, gap: values[2] - ref }
  })
})
</script>
<template>
  <h2>相位旋转的独立贡献</h2>
  <p>
    {{
      study.partition === 'test'
        ? '本轮复用 6.6 已报告的留出原片，属于同一数据划分上的复验。'
        : '本组原片仅用于选轮及验证。'
    }}
    三组对照外，另用相同的五个种子重训关闭旋转的模型。两者使用相同的检索路径、频率和幅值。{{
      study.coverage
    }}
    / {{ study.validation }} 个窗口至少有一条可用的横向参考，统计包含全部窗口。
  </p>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>误差 ↓</th>
          <th>上一轮检索</th>
          <th>关闭旋转重训</th>
          <th>相位对齐</th>
          <th>旋转降误差比例</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="([title, n], k) in metrics" :key="k">
          <th>{{ title }}</th>
          <td v-for="key in ['previous', 'noRotation', 'metrics']" :key="key">
            {{ fmt(summary[key][k].avg, n + 1) }}
          </td>
          <td>{{ gain(k) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <h2>操作特征的系统偏差</h2>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>均值</th>
          <th>示范参照</th>
          <th>上一轮检索</th>
          <th>关闭旋转重训</th>
          <th>相位对齐</th>
          <th>对齐后偏差</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="b in biases" :key="b.title">
          <th>{{ b.title }}</th>
          <td>{{ fmt(b.ref, 4) }}</td>
          <td v-for="(v, i) in b.values" :key="i">{{ fmt(v, 4) }}</td>
          <td>{{ b.gap > 0 ? '+' : '' }}{{ fmt(b.gap, 4) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <p>偏差为生成均值减去示范均值。正负偏差可能抵消，单个窗口的预测能力按绝对误差评估。</p>
  <p v-if="macro && study.partition === 'test'">
    与上一轮相比，平均摆幅缺口从 0.307 缩至 0.154 %D，频率偏高量从 0.430 降至 0.055 Hz。
    逐窗频率绝对误差下降 40.84%，摆幅绝对误差只下降 1.34%。关闭旋转后两项误差均更低。
  </p>
  <h2>横向参考覆盖率及停留偏差</h2>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>复核分组</th>
          <th>原片</th>
          <th>窗口</th>
          <th>摆幅误差 / %D</th>
          <th>频率误差 / Hz</th>
          <th>停留误差 / s</th>
          <th>示范停留 / s</th>
          <th>预测停留 / s</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="g in groups" :key="g.label">
          <th>{{ g.label }}</th>
          <td>{{ g.sources }}</td>
          <td>{{ g.count }}</td>
          <td v-for="([on, off], k) in g.errors" :key="k">{{ fmt(on, 3) }} / {{ fmt(off, 3) }}</td>
          <td>{{ fmt(g.ref, 3) }}</td>
          <td>{{ fmt(g.pred, 3) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <p>
    误差依次列出相位对齐组 /
    关闭旋转重训组。末列取对齐组均值。上下两组分别按参考可用性和示范停留时长划分，同一原片可包含不同类型的窗口。0.5
    s 仅用于事后分析。
  </p>
  <p v-if="macro && study.partition === 'test'">
    启用横向参考的 76 个窗口中，旋转后频率误差仍从 0.288 增至 0.304
    Hz。短停被拉长，长停被压短。相位描述周期位置，无法单独确定停留的起止时刻。
  </p>
</template>
