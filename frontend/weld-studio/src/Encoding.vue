<script setup>
import { computed, ref } from 'vue'
import { fmt } from './research.js'
import Pane from './Pane.vue'
const props = defineProps({ row: Object })
const kinds = ['接头几何', '工件条件', '经验响应', '运动特征', '融合状态']
const layers = computed(() => [
  ...props.row.tokens,
  ...(props.row.language_state ? [props.row.language_state] : []),
])
const max = computed(() => Math.max(0.001, ...layers.value.flat().map(Math.abs)))
const active = ref(null)
function color(value) {
  const tone = value >= 0 ? [9, 108, 171] : [211, 77, 2]
  return (
    'rgb(' + tone.map((x) => Math.round(250 - ((250 - x) * Math.abs(value)) / max.value)).join(',') + ')'
  )
}
</script>
<template>
  <Pane v-if="row.tokens" title="图关系编码" graphic>
    <div class="graphic">
      <svg
        viewBox="0 0 960 288"
        role="img"
        aria-label="图嵌入矩阵和融合状态"
        font-family="Arial,Microsoft YaHei,sans-serif"
        font-size="17"
        fill="#18364c"
      >
        <defs>
          <linearGradient id="matrix">
            <stop offset="0" stop-color="#d34d02" />
            <stop offset=".5" stop-color="#fafafa" />
            <stop offset="1" stop-color="#096cab" />
          </linearGradient>
        </defs>
        <rect width="960" height="288" fill="#fff" />
        <g v-for="(r, i) in layers" :key="i">
          <text x="20" :y="62 + i * 34">{{ kinds[i] }}</text>
          <rect
            v-for="(val, j) in r"
            :key="j"
            :x="107 + j * 17.25"
            :y="40 + i * 34"
            width="16.8"
            height="31.5"
            :fill="color(val)"
            @pointerenter="active = [i, j]"
            @click="active = [i, j]"
            :stroke="active?.[0] === i && active[1] === j ? '#0d273e' : 'none'"
          >
            <title>{{ kinds[i] }} · {{ j + 1 }}　{{ fmt(val, 5) }}</title>
          </rect>
        </g>
        <text
          v-for="n in [1, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]"
          :key="n"
          :x="116 + (n - 1) * 17.25"
          y="26"
          text-anchor="middle"
        >
          {{ n }}
        </text>
        <rect x="170" y="238" width="200" height="14" fill="url(#matrix)" />
        <text x="160" y="251" text-anchor="end">−{{ fmt(max) }}</text>
        <text x="380" y="251">+{{ fmt(max) }}</text>
        <text v-if="active" data-hover="true" x="915" y="251" text-anchor="end">
          {{ kinds[active[0]] }}　维度 {{ active[1] + 1 }}　{{ fmt(layers[active[0]][active[1]], 6) }}
        </text>
      </svg>
    </div>
    <template #caption
      >前四行是图编码器的输出。<template v-if="row.language_state"
        >它们经投影后注入 Fast-RUA 的第 27 号语言层。末行是返回轨迹头的融合向量。</template
      >橙色表示负值，蓝色表示正值，深浅表示幅值。</template
    >
  </Pane>
</template>
