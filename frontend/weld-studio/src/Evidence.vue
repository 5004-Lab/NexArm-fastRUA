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
    const response = samples[0].x.map((_, j) => [
      (100 * j) / (d.value.steps - 1),
      quantile(
        samples.map((r) => r.x[j][1]),
        0.5,
      ),
    ])
    return [
      {
        title: d.value.labels[key] + '  (n = ' + samples.length + ')',
        domain: [0, 100],
        xlabel: '相对时间 / %',
        ylabel: '横向位移 / 尺度',
        lines: [series(d.value.labels[key], response, i, { dash: '' })],
      },
    ]
  }),
)
</script>
<template>
  <Pane v-if="panels.length" title="四类操作模式的横向响应" graphic name="stroke-median">
    <Plate :panels="panels" :columns="2" :legend="false" />
    <template #caption>各类片段按相对时间对齐，实线为逐点中位数。</template>
  </Pane>
</template>
