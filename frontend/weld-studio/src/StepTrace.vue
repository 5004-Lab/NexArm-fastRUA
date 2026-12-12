<script setup>
import { computed } from 'vue'
import { fmt } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({ steps: Array, name: String, active: Boolean })
const last = computed(() => props.steps.at(-1))
const channels = [
  ['trajectory', '轨迹损失', 'Trajectory loss'],
  ['experience', '经验差分损失', 'Contrast loss'],
  ['language', '工具调用损失', 'Tool loss'],
  ['caption', '视频图文损失', 'Caption NLL'],
  ['grad_norm', '梯度范数', 'Gradient norm'],
  ['seconds', '单步用时', 'Time / s'],
]
const columns = computed(() =>
  channels
    .map(([k, title, ylabel], j) => {
      const points = props.steps.map((s, i) => [
        s.step,
        k === 'seconds'
          ? i === 0 && s.step !== 1
            ? null
            : s.seconds - (props.steps[i - 1]?.seconds || 0)
          : s[k],
      ])
      return {
        title,
        ylabel,
        xlabel: 'Step',
        integer: true,
        lines: [series(title, points, j === 3 ? 1 : 0, { dots: points.length < 60 })],
      }
    })
    .filter((p) => p.lines[0].data.some((v) => Number.isFinite(v[1]))),
)
</script>
<template>
  <template v-if="last">
    <Pane :name="name + '-steps'" title="Fast-RUA 逐步训练" graphic>
      <template #tools
        ><span class="source"
          >第 {{ last.epoch }} / {{ last.epochs }} 轮　{{ last.step }} / {{ last.total }} 步</span
        ></template
      >
      <Plate :panels="columns" :legend="false" />
    </Pane>
    <details>
      <summary>批次明细 · {{ steps.length }} 步</summary>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>步</th>
              <th>轨迹组</th>
              <th>图文片段</th>
              <th>轨迹损失</th>
              <th>图文损失</th>
              <th>累计 / s</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in steps.slice().reverse()" :key="row.step">
              <td>{{ row.step }}</td>
              <td>{{ row.last_pair }}</td>
              <td>{{ row.videos.join('、') || '—' }}</td>
              <td>{{ fmt(row.trajectory, 6) }}</td>
              <td>{{ fmt(row.caption, 4) }}</td>
              <td>{{ fmt(row.seconds, 1) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details></template
  >
</template>
