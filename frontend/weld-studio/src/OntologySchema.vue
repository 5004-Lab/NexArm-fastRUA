<script setup>
import { computed } from 'vue'

const props = defineProps({
  ontology: Object,
  primitives: Array,
})

// 5-Layer Hierarchical 11-Class Ontology Schema Diagram (generous spacing, zero edge/box overlap)
const schemaNodes = [
  { id: 'clip', x: 20, y: 132, w: 108, h: 48, title: '示范片段 wᵢ', sub: '观测层 · 多模态窗', fill: '#f3f7fb', stroke: '#4d6b88' },
  { id: 'skill', x: 198, y: 42, w: 120, h: 48, title: '行为模式 yᵢ', sub: '识别层 · 模块IV输出', fill: '#e8f2fb', stroke: '#0072bd' },
  { id: 'context', x: 198, y: 164, w: 120, h: 48, title: '复合操作情境 cᵢ', sub: '情境层 · 三维正交耦合', fill: '#eef7f2', stroke: '#2e7d32' },

  { id: 'posture', x: 382, y: 120, w: 122, h: 38, title: '姿态力场维度 cᵢᵖ', sub: '水平 / 侧抗垂 / 立逆重', fill: '#f4fbf7', stroke: '#388e3c' },
  { id: 'geometry', x: 382, y: 170, w: 122, h: 38, title: '界面几何维度 cᵢᵍ', sub: '窄隙 / 宽幅 / 搭接 / 转折', fill: '#f4fbf7', stroke: '#388e3c' },
  { id: 'phase', x: 382, y: 220, w: 122, h: 38, title: '过程相位维度 cᵢᵗ', sub: '建立 / 巡航 / 驻留 / 收束', fill: '#f4fbf7', stroke: '#388e3c' },

  { id: 'constraint', x: 576, y: 164, w: 124, h: 48, title: '物理耦合约束 bᵢ', sub: '机理层 · 5 类边界约束', fill: '#fff6ec', stroke: '#d95319' },
  { id: 'action', x: 576, y: 42, w: 124, h: 48, title: '规范动作策略 aᵢ', sub: '策略层 · 5 类标准动作', fill: '#e8f2fb', stroke: '#0072bd' },

  { id: 'intent', x: 786, y: 26, w: 134, h: 46, title: '操作控制意图 gᵢ', sub: '目标层 · 因果意图解释', fill: '#f5effa', stroke: '#7e2f8e' },
  { id: 'rhythm', x: 786, y: 98, w: 134, h: 46, title: '幅频节律簇 ρᵢ', sub: '定量层 · 直进度/摆频/驻留', fill: '#fff9e6', stroke: '#b7791f' },
  { id: 'primitive', x: 786, y: 176, w: 134, h: 50, title: '运动基元 S₁–S₄', sub: '动力学层 · 驻留 τ 与行程 ℓ', fill: '#fdf2f2', stroke: '#a2142f' },
]

const byId = Object.fromEntries(schemaNodes.map((n) => [n.id, n]))

const schemaEdges = [
  { from: 'clip', to: 'skill', label: '行为辨识', dx: -4, dy: -12 },
  { from: 'clip', to: 'context', label: '情境映射', dx: -4, dy: 16 },
  { from: 'context', to: 'posture', label: '姿态', dx: -2, dy: -8 },
  { from: 'context', to: 'geometry', label: '几何', dx: 0, dy: -7 },
  { from: 'context', to: 'phase', label: '相位', dx: -2, dy: 14 },
  { from: 'posture', to: 'constraint', label: '', dx: 0, dy: 0 },
  { from: 'geometry', to: 'constraint', label: '耦合触发', dx: 0, dy: -9 },
  { from: 'phase', to: 'constraint', label: '', dx: 0, dy: 0 },
  { from: 'constraint', to: 'action', label: '约束引导', dx: 30, dy: 4 },
  { from: 'skill', to: 'action', label: '规范解释', dx: 0, dy: -8 },
  { from: 'action', to: 'intent', label: '意图归纳', dx: 0, dy: -9 },
  { from: 'action', to: 'rhythm', label: '节律聚类', dx: 0, dy: -7 },
  { from: 'action', to: 'primitive', label: '基元分解', dx: -8, dy: 16 },
]

function edgeLine(e) {
  const a = byId[e.from], b = byId[e.to]
  const x1 = a.x + a.w, y1 = a.y + a.h / 2
  const x2 = b.x, y2 = b.y + b.h / 2
  if (e.from === 'constraint' && e.to === 'action') {
    const cx = a.x + a.w / 2
    return { x1: cx, y1: a.y, x2: cx, y2: b.y + b.h, mx: cx + e.dx, my: (a.y + b.y + b.h) / 2, label: e.label }
  }
  return {
    x1, y1, x2, y2,
    mx: (x1 + x2) / 2 + e.dx,
    my: (y1 + y2) / 2 + e.dy,
    label: e.label,
  }
}

const lines = computed(() => schemaEdges.map(edgeLine))
</script>

<template>
  <div class="ontology-wrap">
    <svg viewBox="0 0 946 292" style="width: 100%; background: #fff; border: 1px solid #c9d3dd">
      <defs>
        <marker id="onto-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#334e68" />
        </marker>
      </defs>
      <!-- Layer Headers -->
      <text x="74" y="20" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748b">I. 示范观测层</text>
      <text x="258" y="20" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748b">II. 辨识与情境层</text>
      <text x="443" y="20" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748b">III. 正交情境子维度</text>
      <text x="638" y="20" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748b">IV. 约束与策略层</text>
      <text x="853" y="20" text-anchor="middle" font-size="10.8" font-weight="600" fill="#64748b">V. 基元与目标层</text>

      <g v-for="(l, i) in lines" :key="i">
        <line :x1="l.x1" :y1="l.y1" :x2="l.x2" :y2="l.y2" stroke="#334e68" stroke-width="1.35" marker-end="url(#onto-arrow)" />
        <text
          v-if="l.label"
          :x="l.mx" :y="l.my"
          text-anchor="middle"
          font-size="10.2"
          fill="#102a43"
          font-family="Arial, sans-serif"
          style="paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round"
        >{{ l.label }}</text>
      </g>
      <!-- Self-transition loop on Motion Primitive -->
      <path d="M 884 226 C 928 266, 778 266, 822 226" fill="none" stroke="#a2142f" stroke-width="1.35" marker-end="url(#onto-arrow)" />
      <text x="853" y="268" text-anchor="middle" font-size="10.2" fill="#a2142f">马尔可夫转移 N_jk</text>

      <g v-for="n in schemaNodes" :key="n.id">
        <rect :x="n.x" :y="n.y" :width="n.w" :height="n.h" rx="3.5" :fill="n.fill" :stroke="n.stroke" stroke-width="1.5" />
        <text :x="n.x + n.w / 2" :y="n.y + (n.h > 40 ? 19 : 15)" text-anchor="middle" font-size="11.5" font-weight="600" fill="#102a43">{{ n.title }}</text>
        <text :x="n.x + n.w / 2" :y="n.y + (n.h > 40 ? 35 : 29)" text-anchor="middle" font-size="9.5" fill="#486581">{{ n.sub }}</text>
      </g>
    </svg>

    <div v-if="ontology?.context_dimensions?.length" class="study-scroll" style="margin-top: 12px">
      <table class="research-table">
        <caption>操作经验本体 · 三维正交操作情境体系定义（11 类细粒度子情境）</caption>
        <thead>
          <tr>
            <th>正交情境维度</th>
            <th>细粒度情境实体</th>
            <th>物理与几何形式化定义</th>
          </tr>
        </thead>
        <tbody>
          <template v-for="dim in ontology.context_dimensions" :key="dim.dim">
            <tr v-for="(item, idx) in dim.items" :key="item.name">
              <th v-if="idx === 0" :rowspan="dim.items.length">{{ dim.dim }}</th>
              <td><b>{{ item.name }}</b></td>
              <td class="wrapcell">{{ item.desc }}</td>
            </tr>
          </template>
        </tbody>
      </table>
    </div>

    <div v-if="primitives?.length" class="study-scroll" style="margin-top: 12px">
      <table class="research-table">
        <caption>操作经验本体 · 四类隐状态动力学运动基元物理标定（S₁–S₄）</caption>
        <thead>
          <tr>
            <th>基元符号</th>
            <th>物理标定命名</th>
            <th>平均速率 / (D/s)</th>
            <th>平均转向角 / rad</th>
            <th>训练集驻留占比</th>
            <th>训练集行程占比</th>
            <th>动力学机理定义</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="pr in primitives" :key="pr.code">
            <th>{{ pr.code }}</th>
            <td><b>{{ pr.name }}</b></td>
            <td>{{ pr.speed_mean.toFixed(4) }}</td>
            <td>{{ pr.angle_mean.toFixed(4) }}</td>
            <td>{{ (pr.dwell_share * 100).toFixed(1) }}%</td>
            <td>{{ (pr.travel_share * 100).toFixed(1) }}%</td>
            <td class="wrapcell">{{ pr.definition }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>
