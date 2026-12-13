<script setup>
import { computed } from 'vue'

const props = defineProps({
  ontology: Object,
  primitives: Array,
})

const schemaNodes = [
  { id: 'clip', x: 75, y: 120, w: 108, h: 44, title: '示范片段 wᵢ', sub: '多模态观测单元', fill: '#f3f7fb', stroke: '#4d6b88' },
  { id: 'skill', x: 245, y: 55, w: 112, h: 44, title: '行为模式 yᵢ', sub: '模块一识别输出', fill: '#e8f2fb', stroke: '#0072bd' },
  { id: 'context', x: 245, y: 185, w: 112, h: 44, title: '操作情境 cᵢ', sub: '5 类标准化情境', fill: '#eef7f2', stroke: '#2e7d32' },
  { id: 'constraint', x: 430, y: 185, w: 116, h: 44, title: '物理约束 bᵢ', sub: '可达与边界约束', fill: '#fff6ec', stroke: '#d95319' },
  { id: 'action', x: 430, y: 55, w: 116, h: 44, title: '动作单元 aᵢ', sub: '规范化连续动作', fill: '#e8f2fb', stroke: '#0072bd' },
  { id: 'intent', x: 615, y: 55, w: 116, h: 44, title: '操作意图 gᵢ', sub: '5 类工艺控制目标', fill: '#f5effa', stroke: '#7e2f8e' },
  { id: 'primitive', x: 615, y: 185, w: 116, h: 44, title: '运动基元 Sₖ', sub: 'S₁–S₄ 动力学基元', fill: '#fdf2f2', stroke: '#a2142f' },
]

const byId = Object.fromEntries(schemaNodes.map((n) => [n.id, n]))

const schemaEdges = [
  { from: 'clip', to: 'skill', label: '行为识别', dx: 0, dy: -8 },
  { from: 'clip', to: 'context', label: '处于情境', dx: 0, dy: 14 },
  { from: 'context', to: 'constraint', label: '施加约束', dx: 0, dy: -7 },
  { from: 'constraint', to: 'action', label: '引导约束', dx: 34, dy: 0 },
  { from: 'skill', to: 'action', label: '规范表征', dx: 0, dy: -7 },
  { from: 'action', to: 'intent', label: '服务意图', dx: 0, dy: -7 },
  { from: 'action', to: 'primitive', label: '基元分解 (τ, ℓ)', dx: 18, dy: -6 },
]

function edgeLine(e) {
  const a = byId[e.from], b = byId[e.to]
  const x1 = a.x + a.w / 2, y1 = a.y + a.h / 2
  const x2 = b.x + b.w / 2, y2 = b.y + b.h / 2
  const angle = Math.atan2(y2 - y1, x2 - x1)
  const sx = x1 + Math.cos(angle) * (a.w * 0.48)
  const sy = y1 + Math.sin(angle) * (a.h * 0.52)
  const ex = x2 - Math.cos(angle) * (b.w * 0.48)
  const ey = y2 - Math.sin(angle) * (b.h * 0.52)
  return {
    x1: sx, y1: sy, x2: ex, y2: ey,
    mx: (sx + ex) / 2 + e.dx,
    my: (sy + ey) / 2 + e.dy,
    label: e.label,
  }
}

const lines = computed(() => schemaEdges.map(edgeLine))
</script>

<template>
  <div class="ontology-wrap">
    <svg viewBox="0 0 800 265" style="width: 100%; background: #fff; border: 1px solid #d5e0ea">
      <defs>
        <marker id="onto-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#3a5266" />
        </marker>
      </defs>
      <g v-for="(l, i) in lines" :key="i">
        <line :x1="l.x1" :y1="l.y1" :x2="l.x2" :y2="l.y2" stroke="#3a5266" stroke-width="1.5" marker-end="url(#onto-arrow)" />
        <text :x="l.mx" :y="l.my" text-anchor="middle" font-size="11" fill="#142d40" font-family="Arial, sans-serif">{{ l.label }}</text>
      </g>
      <!-- Self-transition loop on Motion Primitive -->
      <path d="M 695 229 C 745 258, 605 258, 650 229" fill="none" stroke="#a2142f" stroke-width="1.4" marker-end="url(#onto-arrow)" />
      <text x="673" y="256" text-anchor="middle" font-size="10.5" fill="#a2142f">时序演化 N_jk</text>
      <g v-for="n in schemaNodes" :key="n.id">
        <rect :x="n.x" :y="n.y" :width="n.w" :height="n.h" rx="4" :fill="n.fill" :stroke="n.stroke" stroke-width="1.6" />
        <text :x="n.x + n.w / 2" :y="n.y + 19" text-anchor="middle" font-size="12.5" font-weight="600" fill="#142d40">{{ n.title }}</text>
        <text :x="n.x + n.w / 2" :y="n.y + 35" text-anchor="middle" font-size="10" fill="#475569">{{ n.sub }}</text>
      </g>
    </svg>

    <div v-if="ontology?.contexts?.length" class="study-scroll" style="margin-top: 12px">
      <table class="research-table">
        <thead>
          <tr>
            <th>标准化操作情境</th>
            <th>运动学特征签名</th>
            <th>本体形式化定义</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="c in ontology.contexts" :key="c.name">
            <th>{{ c.name }}</th>
            <td>{{ c.signature }}</td>
            <td class="wrapcell">{{ c.definition }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div v-if="primitives?.length" class="study-scroll" style="margin-top: 12px">
      <table class="research-table">
        <thead>
          <tr>
            <th>基元编号</th>
            <th>物理语义命名</th>
            <th>平均速率</th>
            <th>平均转角 / rad</th>
            <th>驻留占比</th>
            <th>物理定义</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="pr in primitives" :key="pr.code">
            <th>{{ pr.code }}</th>
            <td>{{ pr.name }}</td>
            <td>{{ pr.speed_mean.toFixed(4) }}</td>
            <td>{{ pr.angle_mean.toFixed(4) }}</td>
            <td>{{ (pr.dwell_share * 100).toFixed(1) }}%</td>
            <td class="wrapcell">{{ pr.definition }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
