<script setup>
import { computed } from 'vue'
import { quantile } from './studyMetrics.js'
import { series } from './paper.js'
import Plate from './Plate.vue'
import Pane from './Pane.vue'
const props = defineProps({ data: Object })
const d = computed(() => props.data)
const panels = computed(() =>
  d.value.classes.flatMap((key, i) => {
    const samples = d.value.rows.filter(
      (r) => r.x && r.label === key && ['train', 'validation'].includes(r.split),
    )
    if (!samples.length) return []
    const stats = samples[0].x.map((_, j) => {
      const points = samples.map((r) => r.x[j][1])
      return [(100 * j) / (d.value.steps - 1), ...[0.25, 0.5, 0.75].map((q) => quantile(points, q))]
    })
    return [
      {
        title: d.value.labels[key] + '  (n = ' + samples.length + ')',
        domain: [0, 100],
        xlabel: '相对时间 / %',
        ylabel: '横向位移 / 尺度',
        lines: [
          series(
            d.value.labels[key],
            stats.map(([x, , y]) => [x, y]),
            i,
            { dash: '', band: stats.map(([x, l, , h]) => [x, l, h]) },
          ),
        ],
      },
    ]
  }),
)
</script>
<template>
  <Pane v-if="panels.length" title="四类手法的横向响应" graphic name="stroke-quartiles">
    <Plate :panels="panels" :columns="2" :legend="false" />
    <template #caption
      >合格片段按时长归一化，每段等时采样 64 点。实线为逐点中位数，阴影表示第 25 至 75
      百分位。未做相位配准，阴影同时反映起始相位差及幅度差。</template
    >
  </Pane>
</template>
