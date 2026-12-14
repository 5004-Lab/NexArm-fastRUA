<script setup>
import { computed } from 'vue'
import { stageNames } from './stageStats.js'
import { series } from './paper.js'
import { fmt } from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({ obs: Object, sample: Object, seed: Number })
const charts = computed(() => {
  const ref = props.obs
  const x = props.sample.stage
  const t = ref.times.slice(31).map((v) => v - ref.times[31])
  const line = (name, ys, i) =>
    series(
      name,
      ys.flatMap((y, j) => [
        [t[j], y],
        [t[j + 1], y],
      ]),
      i,
    )
  const panel = (title, ylabel, lines) => ({ title, xlabel: '预测时距 / s', ylabel, lines })
  const prob = (title, values) =>
    panel(
      title,
      '概率 / %',
      stageNames.map((s, j) =>
        line(
          s,
          values.map((v) => 100 * v[j]),
          [0, 1, 3][j],
        ),
      ),
    )
  const time = (states) => {
    let v = 0
    return states.map((s, i) => {
      v += s === 2 ? t[i + 1] - t[i] : 0
      return v
    })
  }
  const signals = (title, axis, a, b, c) =>
    panel(title, axis, [line('示范', a, 2), line('关闭阶段输入', b, 4), line('完整模型', c, 5)])
  const cumulative = (name, states, i) =>
    series(
      name,
      [0, ...time(states)].map((y, j) => [t[j], y]),
      i,
    )
  return [
    prob('检索示范的加权阶段分布', x.prior),
    prob('模型预测的阶段概率', x.prob),
    signals('瞬时速度', '速度 / %D·s⁻¹', ref.speed, x.offSpeed, x.speed),
    panel('累计低速时长', '停留 / s', [
      cumulative('示范', ref.state, 2),
      cumulative('关闭阶段输入', x.offState, 4),
      cumulative('完整模型', x.state, 5),
    ]),
  ]
})
</script>
<template>
  <Pane title="从检索状态到连续调速" :name="'stage-' + obs.code + '-' + seed" graphic>
    <Plate :panels="charts" :columns="2" />
    <template #caption
      >Fig. 6.8i　{{ obs.code }} · 种子 {{ seed }}。前三条训练示范按检索权重合并。预测停留占比为
      {{ fmt(100 * sample.stage.fraction, 1) }}%，生成轨迹累计停留
      {{ fmt(sample.style.dwell, 3) }} s，示范为
      {{ fmt(obs.style.dwell, 3) }} s。关闭阶段输入曲线来自独立重训模型。</template
    >
  </Pane>
</template>
