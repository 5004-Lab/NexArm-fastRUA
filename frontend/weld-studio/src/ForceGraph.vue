<script setup>
import { forceSimulation, forceManyBody, forceLink, forceCollide, forceX, forceY } from 'd3-force'
import { select as d3 } from 'd3-selection'
import { zoom, zoomIdentity } from 'd3-zoom'
import { drag } from 'd3-drag'
import { ref, watch, nextTick, onMounted, onBeforeUnmount, shallowRef, computed, useId } from 'vue'
import Pane from './Pane.vue'
const props = defineProps({ graph: Object, title: { type: String, default: '操作经验知识图谱' } })
const emit = defineEmits(['choose'])
const id = 'force' + useId().replace(/\W/g, '')
const canvas = ref(),
  pan = ref(),
  held = ref(),
  nodes = shallowRef([]),
  edges = shallowRef([]),
  current = ref(0)
const refresh = ref(0)
const info = computed(() => nodes.value[current.value])
const colors = {
  video: ['视频', '#4c8eda'],
  object: ['工件', '#4c8eda'],
  context: ['情境', '#f2aa51'],
  condition: ['工艺边界', '#e78a64'],
  experience: ['手法', '#266197'],
  phase: ['区间', '#5fc3b5'],
  feature: ['特征', '#d8ccf4'],
  primitive: ['动作', '#81ccc5'],
  text: ['意图', '#ef91a1'],
  interpretation: ['模型解读', '#b0db83'],
  track: ['运动基元', '#a1cb77'],
  note: ['专家标注', '#e7889d'],
}
const kinds = computed(() => Object.keys(colors).filter((k) => nodes.value.some((n) => n.kind === k)))
let sim, behaviour, layer
function clamp() {
  for (const n of nodes.value) {
    n.x = Math.max(n.r + 8, Math.min(970 - n.r - 8, n.x))
    n.y = Math.max(n.r + 8, Math.min(558 - n.r - 8, n.y))
  }
  refresh.value++
}
function choose(n) {
  current.value = n.index
  emit('choose', n)
}
function reset() {
  sim?.stop()
  if (!canvas.value) return
  const ns = props.graph.nodes.map((n, i) => {
    const [x, y] = n.anchor || [485 + 330 * Math.cos(i * 2.4), 280 + 205 * Math.sin(i * 2.4)]
    return {
      ...n,
      index: i,
      x,
      y,
      ax: x,
      ay: y,
      r: n.r || (n.kind === 'feature' ? 36 : n.kind === 'experience' ? 47 : 39),
    }
  })
  const links = props.graph.links.map(([source, target, name]) => ({ source, target, name }))
  nodes.value = ns
  edges.value = links
  current.value = props.graph.initial || 0
  sim = forceSimulation(ns)
    .force(
      'edges',
      forceLink(links)
        .id((n) => n.index)
        .distance((l) => (l.name.length > 2 ? 160 : 141))
        .strength((l) => (l.name === '改变' ? 0.07 : 0.23)),
    )
    .force('charge', forceManyBody().strength(-1200).distanceMax(440))
    .force(
      'avoid',
      forceCollide()
        .radius((n) => n.r + 19)
        .strength(0.99)
        .iterations(4),
    )
    .force('x', forceX((n) => n.ax).strength(0.55))
    .force('y', forceY((n) => n.ay).strength(0.6))
    .on('tick', clamp)
    .stop()
  for (let i = 0; i < 140; i++) {
    sim.tick()
    clamp()
  }
  sim.alpha(0.085).restart()
  layer = d3(canvas.value)
  behaviour = zoom()
    .scaleExtent([0.65, 3.2])
    .extent([
      [0, 0],
      [970, 558],
    ])
    .filter((e) => e.type !== 'wheel' || e.ctrlKey || e.metaKey)
    .on('zoom', (e) => pan.value?.setAttribute('transform', e.transform.toString()))
  layer.call(behaviour).on('dblclick.zoom', null).call(behaviour.transform, zoomIdentity)
  nextTick(() => {
    if (!pan.value) return
    d3(pan.value)
      .selectAll('g.f-node')
      .data(ns)
      .call(
        drag()
          .container(pan.value)
          .clickDistance(3)
          .on('start', (e, n) => {
            held.value = n.index
            n.fx = n.x
            n.fy = n.y
            sim.alphaTarget(0.16).restart()
          })
          .on('drag', (e, n) => {
            n.fx = Math.max(n.r + 8, Math.min(962 - n.r, e.x))
            n.fy = Math.max(n.r + 8, Math.min(550 - n.r, e.y))
          })
          .on('end', (e, n) => {
            held.value = null
            sim.alphaTarget(0)
          }),
      )
  })
}
function scale(value) {
  layer?.call(behaviour.scaleBy, value)
}
function edge(l) {
  const a = l.source,
    b = l.target,
    dx = b.x - a.x,
    dy = b.y - a.y,
    s = Math.hypot(dx, dy) || 1
  const p = a.r + 2,
    q = b.r + 5,
    len = Math.max(1, s - p - q)
  const angle = (Math.atan2(dy, dx) * 180) / Math.PI
  const x = a.x + (p * dx) / s,
    y = a.y + (p * dy) / s
  return {
    tr: `translate(${x} ${y}) rotate(${angle})`,
    len,
    flip: Math.abs(angle) > 90,
    active: a.index === current.value || b.index === current.value,
  }
}
const paths = computed(() => {
  refresh.value
  return edges.value.map((l) => ({ ...l, ...edge(l) }))
})
onMounted(reset)
watch(() => props.graph, reset)
onBeforeUnmount(() => {
  sim?.stop()
  layer?.on('.zoom', null)
})
</script>
<template>
  <Pane :title="title" graphic>
    <template #tools>
      <button class="textbtn" aria-label="缩小图谱" @click="scale(0.81)">−</button>
      <button class="textbtn" aria-label="放大图谱" @click="scale(1.24)">＋</button>
      <button class="textbtn" @click="reset">重排</button>
    </template>
    <div class="graphic">
      <svg
        ref="canvas"
        viewBox="0 -40 970 604"
        role="group"
        aria-label="可拖动的力导向知识图谱"
        font-family="Arial,Microsoft YaHei,sans-serif"
        font-size="16"
        fill="#122e46"
        :data-revision="refresh"
      >
        <defs>
          <marker
            v-for="(color, j) in ['#8797a2', '#155f86']"
            :key="j"
            :id="id + j"
            markerUnits="userSpaceOnUse"
            viewBox="0 0 10 9"
            refX="6.8"
            refY="4.5"
            markerWidth="10"
            markerHeight="9"
            orient="auto"
          >
            <path d="M0 0L9 4.5L0 9Z" :fill="color" />
          </marker>
        </defs>
        <rect y="-40" width="970" height="604" fill="white" />
        <g
          v-for="(k, i) in kinds"
          :key="k"
          :transform="'translate(' + (490 - kinds.length * 55 + i * 110) + ' -17)'"
        >
          <circle r="7" :fill="colors[k][1]" stroke="#6a7d89" stroke-width=".75" />
          <text x="14" y="6">{{ colors[k][0] }}</text>
        </g>
        <g ref="pan">
          <g v-for="(l, i) in paths" :key="i" :transform="l.tr">
            <path
              :d="'M0 0H' + l.len"
              :stroke="l.active ? '#155f86' : '#909faa'"
              :stroke-width="l.active ? 2.5 : 1.7"
              :marker-end="'url(#' + id + (l.active ? 1 : 0) + ')'"
            />
            <text
              v-if="l.len > l.name.length * 15 + 4"
              :transform="'translate(' + l.len / 2 + ' 0) rotate(' + (l.flip ? 180 : 0) + ')'"
              text-anchor="middle"
              y="5"
              stroke="#fff"
              stroke-width="6"
              paint-order="stroke"
              :fill="l.active ? '#155f86' : '#485c6c'"
              font-size="15"
            >
              {{ l.name }}
            </text>
          </g>
          <g
            v-for="(n, i) in nodes"
            :key="i"
            class="f-node"
            :transform="'translate(' + n.x + ' ' + n.y + ')'"
            tabindex="0"
            role="button"
            :aria-label="n.name + ' ' + (n.value || '')"
            @click="choose(n)"
            @keydown.enter="choose(n)"
            @keydown.space.prevent="choose(n)"
            style="cursor: grab"
          >
            <title>{{ n.title || n.name }}</title>
            <circle
              v-if="i === current || i === held"
              :r="n.r + 5"
              fill="none"
              stroke="#127aa0"
              stroke-width="2"
            />
            <circle
              :r="n.r"
              :fill="colors[n.kind][1]"
              stroke="#18334b"
              stroke-opacity=".32"
              stroke-width="1.5"
            />
            <text
              text-anchor="middle"
              :fill="['video', 'object', 'experience'].includes(n.kind) ? 'white' : '#192e42'"
            >
              <tspan x="0" :y="n.value ? -3 : 6" font-weight="600">{{ n.name }}</tspan>
              <tspan v-if="n.value" x="0" y="17" font-family="Arial, Microsoft YaHei" font-size="15">
                {{ n.value }}
              </tspan>
            </text>
          </g>
        </g>
      </svg>
    </div>
    <template #caption
      ><div class="detail" v-if="info">
        <strong>{{ info.name }}</strong
        >　{{ info.title || info.value }}
        <button
          v-if="info.time != null"
          class="textbtn"
          @click="emit('choose', { ...info, seek: true })"
        >
          定位 {{ info.time.toFixed(2) }} s
        </button>
      </div></template
    >
  </Pane>
</template>
<style scoped>
.legend .dot {
  width: 14px;
  height: 14px;
  border-radius: 50%;
  border: 1px solid #19324b40;
}
.f-node:focus {
  outline: none;
}
.f-node:hover circle:last-of-type,
.f-node:focus circle:last-of-type {
  stroke: #18334b;
  stroke-opacity: 1;
  stroke-width: 2.5;
}
svg {
  touch-action: none;
  cursor: move;
}
.detail {
  min-height: 38px;
}
</style>
