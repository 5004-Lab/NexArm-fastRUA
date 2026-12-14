<script setup>
import { computed } from 'vue'
import { fmt } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({ obs: Object, sample: Object, seed: Number })
const charts = computed(() => {
  const { obs: r, sample: x } = props
  const c = x.comparison
  const t = r.times.slice(31).map((v) => v - r.times[31])
  const dt = r.times
    .slice(1, 32)
    .map((s, i) => s - r.times[i])
    .sort((a, b) => a - b)[15]
  function wave(name, values, col) {
    return series(
      name,
      values.map((v, i) => [t[i], v]),
      col,
    )
  }
  function guide(name, values, col) {
    return series(
      name,
      [0, ...values].map((v, i) => [i * dt, v]),
      col,
    )
  }
  return [
    {
      title: '(a) 输入参考',
      xlabel: '预测时距 / s',
      ylabel: '横移 / %D',
      lines: [guide('未旋转', c.original, 1), guide('已对齐', c.guide, 0)],
    },
    {
      title: '(b) 生成动作',
      xlabel: '观测后时间 / s',
      ylabel: '去趋势横移 / %D',
      lines: [
        wave('示范', r.style.signal, 4),
        wave('关闭旋转', c.without.signal, 1),
        wave('已对齐', x.style.signal, 0),
      ],
    },
  ]
})
const active = computed(() => props.sample.retrieved.filter((r) => r.phase.gain > 0).length)
</script>
<template>
  <Pane title="示范的相位校正" :name="'phase-' + obs.code + '-' + seed" graphic>
    <Plate :panels="charts" :columns="2" />
    <template #caption
      >Fig. 6.7h　{{ obs.code }} · 种子
      {{ seed }}。左图按前缀采样间隔重建输入，右图按记录时刻对比独立重训的输出。横向参考有效
      {{ active }} / 3 条。</template
    >
  </Pane>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>训练路径</th>
          <th>观测主频 / Hz</th>
          <th>示范主频 / Hz</th>
          <th>旋转角 / °</th>
          <th>周期可信权重</th>
          <th>检索权重</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="{ path, phase: p, weight } in sample.retrieved" :key="path">
          <th>{{ path }}</th>
          <td>{{ fmt(p.queryHz, 3) }}</td>
          <td>{{ fmt(p.donorHz, 3) }}</td>
          <td>{{ p.gain > 0 ? fmt((p.shiftRad * 180) / Math.PI, 1) : '未启用' }}</td>
          <td>{{ fmt(p.gain, 3) }}</td>
          <td>{{ fmt(weight, 3) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>
