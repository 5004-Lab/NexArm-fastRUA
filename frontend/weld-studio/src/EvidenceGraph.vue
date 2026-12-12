<script setup>
import { computed } from 'vue'
import { fields, fmt, quality, primitives, stageTitle } from './research.js'
import ForceGraph from './ForceGraph.vue'
const props = defineProps({ row: Object })
defineEmits(['jump'])
const phases = ['before', 'during', 'after']
const units = ['归一化速率', '相对弦长', '周期 / 段', '比例']
const keys = ['advance', 'amplitude', 'frequency', 'dwell']
const graph = computed(() => {
  const v = props.row
  const nodes = [],
    links = []
  const add = (kind, name, value, anchor, title, time, r = 40) =>
    nodes.push({ kind, name, value, anchor, title, time, r }) - 1
  const video = add('video', '操作视频', v.source_id, [486, 61], v.title, 0, 44)
  const text = add('text', '视频描述', '', [230, 62], v.caption, 0)
  const context = add(
    'context',
    '工况',
    v.process.includes('MAG') ? 'MAG' : v.process.includes('GTAW') ? 'GTAW' : '影像记录',
    [745, 60],
    v.process,
  )
  links.push([video, text, '描述'], [video, context, '记录'])
  const center = add(
    'track',
    '工作点',
    v.points.length + ' 点',
    [486, 201],
    v.span
      ? quality[v.quality] + '，观测时间 ' + v.span.map((x) => fmt(x)).join('–') + ' 秒。'
      : v.reason,
    v.span?.[0],
    44,
  )
  links.push([video, center, '跟踪'])
  if (v.features && v.profile) {
    phases.forEach((phase, k) => {
      const fraction = [0.15, 0.5, 0.85][k]
      const idx = v.profile.reduce(
        (j, q, i) => (Math.abs(q[0] - fraction) < Math.abs(v.profile[j][0] - fraction) ? i : j),
        0,
      )
      const time = v.span[0] + (idx / (v.profile.length - 1)) * (v.span[1] - v.span[0])
      const x = [146, 485, 824][k]
      const n = add(
        'phase',
        ['前段', '中段', '后段'][k],
        ['0–30%', '30–70%', '70–100%'][k],
        [x, k === 1 ? 347 : 228],
        '按观测弦长划分位置，点击定位到本段代表帧。',
        time,
        43,
      )
      links.push([center, n, '分段'])
      const pos = [
        [
          [52, 127],
          [52, 327],
          [176, 410],
          [305, 304],
        ],
        [
          [340, 445],
          [432, 506],
          [554, 506],
          [645, 445],
        ],
        [
          [920, 127],
          [920, 327],
          [802, 410],
          [669, 304],
        ],
      ][k]
      for (let j = 0; j < 4; j++) {
        const a = v.features[phase][keys[j]]
        if (a == null) continue
        const val = j === 3 ? fmt(a * 100, 1) + '%' : fmt(a, 3)
        const feature = add(
          'feature',
          ['推进', '横偏', '频率', '停留'][j],
          val,
          pos[j],
          ['前段', '中段', '后段'][k] + '的' + fields[j] + '为 ' + fmt(a, 6) + '（' + units[j] + '）。',
          time,
          38,
        )
        links.push([n, feature, '估计'])
      }
    })
  } else {
    const evidence = add(
      'experience',
      v.points.length ? '像素观测' : '待复核',
      null,
      [490, 393],
      v.reason,
    )
    links.push([center, evidence, '质量判定'])
  }
  for (const n of Object.values(v.notes.latest)) {
    const note = add(
      'note',
      primitives[n.primitive],
      stageTitle[n.phase],
      [340 + 135 * phases.indexOf(n.phase), 130],
      n.condition + '。' + n.text + ' ' + n.reason,
      n.start,
      40,
    )
    links.push([text, note, n.reviewed ? '复核' : '标注'])
  }
  return { nodes, links, initial: center }
})
</script>
<template>
  <ForceGraph
    :graph="graph"
    @choose="
      (n) => {
        if (n.time != null) $emit('jump', n.time, n.seek)
      }
    "
  />
</template>
