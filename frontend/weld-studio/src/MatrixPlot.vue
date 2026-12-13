<script setup>
import { computed } from 'vue'
import { colour, graduations } from './paper.js'
const props = defineProps({
  chart: Object,
  decimals: { type: Number, default: 3 },
  integer: Boolean,
  bars: Boolean,
  label: String,
})
const leftPad = computed(() => {
  const maxLen = Math.max(6, ...props.chart.y.map((s) => String(s).length))
  return Math.min(275, Math.max(125, maxLen * 13 + 22))
})
const cell = computed(() => {
  const maxCol = Math.max(4, ...props.chart.x.map((s) => String(s).length))
  return Math.max(props.chart.x.length > 5 ? 67 : 86, maxCol * 11 + 18)
})
const max = computed(() => Math.max(...props.chart.values.flat(), Number.EPSILON))
const axis = computed(() =>
  graduations(
    [
      {
        data: [
          [0, 0],
          [max.value, 0],
        ],
      },
    ],
    0,
    [0, max.value * 1.025],
    5,
  ),
)
const grid = computed(() => (props.bars ? 566 : cell.value * props.chart.x.length))
const step = computed(() => (props.bars ? props.chart.x.length * 9 + 12 : 43))
const h = computed(() => props.chart.y.length * step.value)
const color = (v) => {
  const q = v / max.value
  return 'rgb(' + [245 - 241 * q, 249 - 159 * q, 253 - 104 * q].map(Math.round).join(',') + ')'
}
</script>
<template>
  <div class="matrix-wrap">
    <svg
      role="img"
      :aria-label="label"
      :viewBox="'0 0 ' + (grid + leftPad + 28) + ' ' + (h + 102)"
      :style="{
        minWidth: bars ? '560px' : '420px',
        width: '100%',
        maxHeight: bars ? '540px' : '380px',
        font: '13.5px Arial, Microsoft YaHei, sans-serif',
        background: 'white',
      }"
    >
      <g :transform="'translate(' + leftPad + ',46)'" fill="#1b2e40">
        <template v-if="bars">
          <g
            v-for="(k, j) in chart.x"
            :transform="'translate(' + (j * grid) / chart.x.length + ',-30)'"
          >
            <rect width="18" height="9" :fill="colour[j]" />
            <text x="24" y="10">{{ k }}</text>
          </g>
          <g v-for="k in axis.ticks" :transform="'translate(' + (k.value / max) * grid * 0.975 + ',0)'">
            <path :d="'M0 0V' + h" stroke="#dae4eb" />
            <text :y="h + 21" text-anchor="middle">{{ +k.value.toPrecision(3) }}</text>
          </g>
          <path :d="'M0 0V' + h + 'H' + grid" stroke="#172837" fill="none" />
        </template>
        <text v-else v-for="(k, j) in chart.x" :x="(j + 0.5) * cell" y="-12" text-anchor="middle">
          {{ k }}
        </text>
        <g v-for="(row, i) in chart.values" :transform="'translate(0,' + i * step + ')'">
          <text x="-11" :y="step / 2 + 5" text-anchor="end">{{ chart.y[i] }}</text>
          <g
            v-for="(v, j) in row"
            :transform="bars ? 'translate(0,' + (6 + j * 9) + ')' : 'translate(' + j * cell + ',0)'"
          >
            <title>{{ chart.y[i] }} · {{ chart.x[j] }}　{{ v.toFixed(6) }}</title>
            <rect v-if="bars" :width="(v / max) * grid * 0.975" height="7" :fill="colour[j]" />
            <template v-else>
              <rect :width="cell" :height="step" :fill="color(v)" stroke="#fff" />
              <text
                text-anchor="middle"
                :x="cell / 2"
                :y="step / 2 + 5"
                :fill="v / max > 0.58 ? 'white' : '#162a39'"
              >
                {{ v.toFixed(integer ? 0 : decimals) }}
              </text>
            </template>
          </g>
        </g>
        <text :x="grid / 2" :y="h + 43" text-anchor="middle">{{ label }}</text>
      </g>
    </svg>
  </div>
</template>
<style scoped>
.matrix-wrap {
  overflow: auto;
}
svg {
  display: block;
}
</style>
