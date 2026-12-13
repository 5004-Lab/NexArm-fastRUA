<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { steps } from './methods.js'

const props = defineProps({ id: String, number: String })
const step = computed(() => steps[props.id])
const math = (expression) =>
  katex.renderToString(expression, { displayMode: true, strict: 'ignore', trust: false })
const rules = [
  ['三角运条', '周期折叠后，环行一致性 ρ ≥ 0.68，三角填充率 η ≥ 0.62，另检查边长、高度和噪声。'],
  [
    '直线形',
    '非周期段。主轴能量比 > 0.90、方向性 > 0.71、相对偏离 < 0.16，位移至少为 14 px 且不小于噪声的 10 倍。',
  ],
  ['锯齿形', '稳定周期段。至少 4 个弓高样本，|med b| < 0.065 且 med |b| < 0.16。'],
  ['月牙形', '稳定周期段。|med b| > 0.115 且弯曲同向率 ≥ 75%。另有频谱支持的短窗判据。'],
]
</script>
<template>
  <div class="explain" role="group" :aria-label="step[0]">
    <div class="equations">
      <div v-for="i in [1, 2]" :key="i" class="eq">
        <div class="equation">
          <div class="math" v-html="math(step[i * 2 - 1])"></div>
          <span>({{ number }}.{{ i }})</span>
        </div>
        <p class="notation">{{ step[i * 2] }}</p>
      </div>
    </div>
  </div>
  <details v-if="id === 'techniques'" class="protocol rule-notes">
    <summary>四类判据及讲解辅助规则</summary>
    <table class="research-table">
      <tbody>
        <tr v-for="r in rules" :key="r[0]">
          <th>{{ r[0] }}</th>
          <td>{{ r[1] }}</td>
        </tr>
      </tbody>
    </table>
    <p>
      先检验三角闭环。往复周期至少含 4 个换向点，周期变异系数不超过 0.30，中位周期至少 0.44
      s。常规判别还要求至少 5 个换向点和重复评分不小于
      1.2。几何证据不足时，明确讲解可辅助判断周期摆动或单向推进。存在场景分歧的记录不进入监督集。
    </p>
  </details>
</template>
<style scoped>
.equations {
  display: contents;
}
.eq {
  min-width: 0;
  align-self: start;
}
.explain {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 20px;
  align-items: center;
  margin: 12px 0;
}
.explain .equation {
  font-size: 15px;
  gap: 7px;
  padding: 8px 10px;
  margin-top: 0;
}
.explain .figure {
  margin: 0;
  min-width: 0;
}
.explain .notation {
  font-size: 15px;
  line-height: 1.6;
}
.eq:last-child p {
  margin-bottom: 0;
}
.rule-notes summary {
  cursor: pointer;
  color: #005c95;
  font-weight: 600;
}
.rule-notes th {
  white-space: nowrap;
}
.rule-notes {
  overflow: auto;
}
@media (max-width: 1190px) {
  .explain {
    grid-template-columns: 100%;
    gap: 8px;
  }
  .explain .figure {
    width: 100%;
    max-width: 670px;
    justify-self: center;
  }
}
</style>
