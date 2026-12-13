<script setup>
import { useId, ref, onMounted, onUnmounted } from 'vue'
const box = ref(null),
  narrow = ref(false)
let observer
onMounted(() => {
  observer = new ResizeObserver(([e]) => {
    narrow.value = e.contentRect.width < 690
  })
  observer.observe(box.value)
})
onUnmounted(() => observer?.disconnect())
defineProps({ stages: Array, title: String })
const marker = 'arrow' + useId().replace(/\W/g, '')
</script>
<template>
  <div ref="box" style="overflow: auto">
    <svg
      :viewBox="narrow ? '0 0 320 418' : '0 0 1160 122'"
      role="img"
      :aria-label="title"
      xmlns="http://www.w3.org/2000/svg"
      style="
        display: block;

        width: 100%;
        max-height: 400px;
        background: white;
        font-family: Arial, 'Microsoft YaHei', sans-serif;
      "
    >
      <defs>
        <marker :id="marker" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
          <path d="M0 0L8 4L0 8Z" fill="#172e42" />
        </marker>
      </defs>
      <g
        v-for="(step, i) in stages"
        :key="i"
        :transform="
          narrow ? 'translate(59 ' + (i * 111 - 22) + ')' : 'translate(' + (i * 315 + 6) + ' 0)'
        "
        text-anchor="middle"
      >
        <rect x="1" y="32" width="201" height="64" fill="#fff" stroke="#172e42" stroke-width="1.8" />
        <text x="102" y="71" fill="#122940" :font-size="step[0].length > 9 ? 18 : 21" font-weight="600">
          {{ step[0] }}
        </text>
        <template v-if="i < stages.length - 1">
          <path
            :d="narrow ? 'M102 97V140' : 'M203 64H312'"
            fill="none"
            stroke="#172e42"
            stroke-width="1.8"
            :marker-end="'url(#' + marker + ')'"
          />
          <text
            :x="narrow ? 158 : 259"
            :y="narrow ? 125 : 51"
            fill="#064e7d"
            font-size="18"
            font-family="Cambria,serif"
            font-style="italic"
          >
            {{ step[2] }}
          </text>
        </template>
      </g>
    </svg>
  </div>
</template>
