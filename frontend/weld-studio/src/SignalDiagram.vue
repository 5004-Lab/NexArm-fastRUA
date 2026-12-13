<script setup>
import { useId, ref, onMounted, onBeforeUnmount } from 'vue'
defineProps({ stages: Array, title: String })
const container = ref(null)
const compact = ref(false)
let observer
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    const w = entry.contentRect.width
    if (w) compact.value = w < 820
  })
  observer.observe(container.value)
})
onBeforeUnmount(() => observer?.disconnect())
const coordinates = [
  [3, 0],
  [289, 0],
  [289, 140],
  [3, 140],
]
function offset(i) {
  return 'translate(' + (compact.value ? coordinates[i].join(' ') : [i * 286 + 3, 0].join(' ')) + ')'
}
function connector(i) {
  if (!compact.value || i === 0) return 'M218 60H281'
  if (i === 1) return 'M108 101V154'
  if (i === 2) return 'M-2 60H-65'
  return 'M108 101v26'
}
const uid = 'arrow' + useId().replace(/\W/g, '')
// Original line glyphs describe operators, not recorded data.
const glyph = {
  video: 'M2 5H34V31H2Z M10 5V31M26 5V31M2 12H10M2 23H10M26 12H34M26 23H34M15 13L22 18L15 23Z',
  text: 'M4 2H25L32 9V34H4Z M23 2V11H32 M9 16H26M9 22H26M9 28H20',
  window: 'M1 26H35M4 22V30M12 22V30M20 22V30M28 22V30M4 6H20V11H4ZM14 14H32V19H14Z',
  frame:
    'M2 12V3H11M25 3H34V12M2 24V33H11M25 33H34V24M9 18H27M18 9V27M13 18A5 5 0 1 0 23 18A5 5 0 1 0 13 18',
  wave: 'M1 18Q5 -7 10 18T19 18T28 18T36 18M1 30H35',
  offset: 'M3 14H22V33H3ZM14 22H33V3H14ZM8 25L27 8M20 8H27V15',
  axis: 'M3 3V32H34M10 25L29 6M23 6H29V12M10 25H29V17',
  triangle: 'M2 29L10 7L18 29H2M18 29L26 7L34 29H18M10 7H26',
  decision: 'M3 7H12M3 18H12M3 29H12M12 7L21 18L12 29M12 18H34M28 12L34 18L28 24',
  curve: 'M2 28C12 -17 20 53 34 6M1 29H5M32 6H36M12 10H16M21 26H25',
  graph:
    'M8 11L15 6M20 7L28 13M7 17L15 28M29 18L21 28M17 10V26M14 5A4 4 0 1 0 22 5A4 4 0 1 0 14 5M1 14A4 4 0 1 0 9 14A4 4 0 1 0 1 14M27 15A4 4 0 1 0 35 15A4 4 0 1 0 27 15M14 30A4 4 0 1 0 22 30A4 4 0 1 0 14 30',
  tree: 'M1 4H14V12H1M14 8H25V28H14M1 24H14V32H1M25 18H35',
  batch: 'M2 4H34V32H2ZM10 4V32M18 4V32M26 4V32M2 13H34M2 23H34',
}
</script>
<template>
  <div class="diagram-scroll" ref="container">
    <svg
      :viewBox="compact ? '0 0 508 274' : '0 0 1150 104'"
      :aria-label="title"
      role="img"
      xmlns="http://www.w3.org/2000/svg"
      font-family="Arial, Microsoft YaHei, sans-serif"
    >
      <title>{{ title }}</title>
      <defs>
        <marker
          :id="uid"
          viewBox="0 0 8 8"
          refX="7"
          refY="4"
          markerWidth="6"
          markerHeight="6"
          orient="auto"
        >
          <path d="M0 0L8 4L0 8Z" fill="#315069" />
        </marker>
      </defs>
      <rect width="100%" height="100%" fill="white" />
      <g v-for="([name, detail, signal, icon], i) in stages" :key="name" :transform="offset(i)">
        <rect
          y="19"
          width="216"
          height="80"
          rx="3"
          :fill="i === 3 ? '#eff8f7' : i === 0 ? '#f0f6fc' : '#fafcfe'"
          :stroke="i === 3 ? '#157e77' : '#89a9c1'"
          stroke-width="1.25"
        />
        <g
          transform="translate(14,41)"
          :stroke="i === 3 ? '#11766e' : '#08669f'"
          fill="none"
          stroke-width="2.1"
          stroke-linejoin="round"
          stroke-linecap="round"
        >
          <path :d="glyph[icon]" />
        </g>
        <text x="64" y="51" font-size="18" font-weight="600" fill="#102f49">{{ name }}</text>
        <text x="64" y="78" font-size="16" fill="#3c5871">{{ detail }}</text>
        <path :d="connector(i)" :marker-end="'url(#' + uid + ')'" stroke="#315069" stroke-width="1.7" />
        <text
          :x="compact ? [250, 158, -35, 158][i] : 250"
          :y="compact ? [46, 132, 46, 121][i] : 46"
          fill="#123c57"
          text-anchor="middle"
          font-size="16"
          font-weight="600"
        >
          {{ signal }}
        </text>
      </g>
    </svg>
  </div>
</template>
<style scoped>
.diagram-scroll {
  overflow-x: auto;
}
svg {
  width: 100%;
  min-width: 0;
  display: block;
  max-height: 320px;
}
</style>
