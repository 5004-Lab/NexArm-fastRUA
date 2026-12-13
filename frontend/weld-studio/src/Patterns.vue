<script setup>
import { computed, ref, watch } from 'vue'
import { studio, fmt, downloadJson } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import ForceGraph from './ForceGraph.vue'

const props = defineProps({ report: Object, part: String })
const emit = defineEmits(['seek'])
const modeIndex = ref(0),
  page = ref(0),
  focus = ref(0)
const clips = computed(() => props.report.clips)
const all = computed(
  () =>
    new Map(clips.value.flatMap((c) => c.segments.map((s) => [s.id, { ...s, source: c.source_id }]))),
)
const mode = computed(() => props.report.patterns[modeIndex.value])
const members = computed(() => mode.value?.members.map((id) => all.value.get(id)) || [])
const examples = computed(() => members.value.slice(page.value * 6, page.value * 6 + 6))
const names = { advance: '推进速率', lateral: '横向幅度', slow: '低速占比' }
const interval = (s) => fmt(s.start, 2) + ' – ' + fmt(s.end, 2) + ' s'
const panels = computed(() =>
  ['推进位移', '横向位移'].map((title, j) => ({
    title,
    xlabel: 'Relative time / s',
    ylabel: j ? 'Δd / L' : 'Δs / L',
    lines: examples.value.map((s, i) =>
      series(
        'S' + (page.value * 6 + i + 1),
        s.curve.map((p) => [p[0] - s.start, p[j + 1] - s.curve[0][j + 1]]),
        i,
      ),
    ),
  })),
)
const clip = computed(() => clips.value.find((c) => c.id === studio.clip) || clips.value[0])
watch(clip, () => (focus.value = 0))
const windows = computed(() => clip.value?.windows.filter((w) => w.text) || [])
const span = computed(() => windows.value.slice(4 * focus.value, 4 * focus.value + 4))
const subpage = ref(0)
watch([clip, focus], () => (subpage.value = 0))
const overlap = (s) =>
  !span.value.length || (s.end > span.value[0].start && s.start < span.value.at(-1).end)
const pieces = computed(() => clip.value?.segments.filter(overlap) || [])
const notes = computed(() => clip.value?.notes.filter(overlap) || [])
const pages = computed(() => Math.ceil(Math.max(pieces.value.length / 4, notes.value.length / 2)))
const graph = computed(() => {
  const c = clip.value,
    nodes = []
  if (!c) return { nodes, links: [] }
  const data = props.report.graph,
    uid = c.id
  const add = (id, kind, name, title, x, y, value, time) =>
    nodes.push({ id, kind, name, title, anchor: [x, y], value, time, clip: uid })
  add(uid, 'video', '示范视频', uid, 285, 268, c.source_id.length <= 8 ? c.source_id : null, 0)
  if (c.process) add(uid + '-process', 'context', '工况', c.process, 84, 155)
  if (c.caption) add(uid + '-caption', 'text', '片段描述', c.caption, 75, 370)
  const period = span.value
  const parts = pieces.value.slice(4 * subpage.value, 4 * subpage.value + 4)
  const even = (i, n) => 275 + (i - (n - 1) / 2) * 137
  period.forEach((w, i) =>
    add(
      w.id,
      'interpretation',
      '解读',
      interval(w) + '　' + w.text,
      425,
      even(i, period.length),
      fmt(w.start, 1) + ' s',
      w.start,
    ),
  )
  parts.forEach((s, i) =>
    add(
      s.id,
      'primitive',
      '基元 ' + s.index,
      interval(s) +
        '　' +
        Object.entries(s.features)
          .map(([k, v]) => names[k] + ' ' + fmt(v, 3))
          .join('　'),
      580,
      even(i, parts.length),
      fmt(s.start, 1) + ' s',
      s.start,
    ),
  )
  const modes = props.report.patterns.filter((m) => parts.some((s) => s.pattern === m.id))
  modes.forEach((m, i) => {
    add(
      m.id,
      'experience',
      '候选模式',
      m.id + ' · ' + m.clips + ' 个片段 · 待复核',
      760,
      even(i, modes.length),
      m.sources + ' 部原片',
    )
    if (modes.length === 1)
      Object.entries(m.features).forEach(([k, v], j) =>
        add(m.id + '-' + k, 'feature', names[k], '特征中位数 ' + fmt(v, 5), 915, even(j, 3), fmt(v, 3)),
      )
  })
  notes.value
    .slice(2 * subpage.value, 2 * subpage.value + 2)
    .forEach((n, i) =>
      add(
        uid + '-' + n.revision,
        'note',
        n.reviewed ? '已复核' : '待核讲解',
        n.text,
        225,
        65 + 410 * i,
        null,
        n.start,
      ),
    )
  const idx = new Map(nodes.map((n, i) => [n.id, i]))
  const links = data.edges
    .filter(([a, , b]) => idx.has(a) && idx.has(b))
    .map(([a, r, b]) => [idx.get(a), idx.get(b), r])
  return {
    nodes,
    links,
    initial: Math.max(
      0,
      nodes.findIndex((n) => n.kind === 'interpretation'),
    ),
  }
})
function seek(node) {
  if (node.seek) emit('seek', node.clip, node.time)
}
</script>
<template>
  <section class="chapter" id="patterns" v-if="part === 'patterns'">
    <h3>跨视频模式归纳</h3>
    <div class="tablebox">
      <table>
        <thead>
          <tr>
            <th>输入片段</th>
            <th>时段解读</th>
            <th>动作基元</th>
            <th>分析结果</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="c in clips" :key="c.id" :class="{ selected: c.id === studio.clip }">
            <td>
              <button class="textbtn" :title="c.id" @click="emit('seek', c.id, 0)">
                {{ c.imported ? c.title : c.id }}
              </button>
            </td>
            <td>{{ c.windows.filter((w) => w.text).length }}</td>
            <td>{{ c.segments.length }}</td>
            <td>
              {{
                c.interpret_error ||
                c.reason ||
                (c.segments.some((s) => s.pattern) ? '发现重复动作' : '单段观测')
              }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <template v-if="mode">
      <div class="controls">
        <select aria-label="候选模式" v-model.number="modeIndex" @change="page = 0">
          <option v-for="(m, i) in report.patterns" :key="m.id" :value="i">
            模式 {{ i + 1 }} · {{ m.id }}
          </option>
        </select>
        <span>{{ mode.sources }} 部原片 · {{ mode.clips }} 个片段 · {{ members.length }} 个基元</span>
        <span class="source">待复核</span>
        <select v-if="members.length > 6" aria-label="基元组" v-model.number="page">
          <option v-for="i in Math.ceil(members.length / 6)" :key="i" :value="i - 1">
            第 {{ i }} 组
          </option>
        </select>
      </div>
      <Pane title="同一候选模式下的运动曲线" graphic :name="mode.id"
        ><Plate :panels="panels" :columns="2"
      /></Pane>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>编号</th>
              <th>来源</th>
              <th>视频时间</th>
              <th>相对推进速率</th>
              <th>横向幅度</th>
              <th>低速占比</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(s, i) in examples" :key="s.id">
              <td>S{{ page * 6 + i + 1 }}</td>
              <td :title="s.clip">{{ s.source }}</td>
              <td>
                <button class="textbtn" @click="emit('seek', s.clip, s.start)">
                  {{ interval(s) }}
                </button>
              </td>
              <td v-for="(_, k) in names" :key="k">{{ fmt(s.features[k], 4) }}</td>
            </tr>
            <tr>
              <th colspan="3">按原片汇总的中位数</th>
              <th v-for="(_, k) in names" :key="k">{{ fmt(mode.features[k], 4) }}</th>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
    <p v-else>当前没有在多部独立原片中重复出现的动作模式。</p>
  </section>
  <section class="chapter" id="net" v-if="clip && part === 'net'">
    <h3>时序经验图谱</h3>
    <div class="controls">
      <select aria-label="图谱片段" :value="clip.id" @change="studio.clip = $event.target.value">
        <option v-for="c in clips" :key="c.id" :value="c.id">{{ c.imported ? c.title : c.id }}</option>
      </select>
      <select v-if="windows.length > 4" v-model.number="focus" aria-label="图谱时段">
        <option v-for="i in Math.ceil(windows.length / 4)" :key="i" :value="i - 1">
          {{ fmt(windows[(i - 1) * 4].start, 1) }} –
          {{ fmt(windows[Math.min(i * 4, windows.length) - 1].end, 1) }} s
        </option>
      </select>
      <select v-if="pages > 1" v-model.number="subpage" aria-label="图谱分组">
        <option v-for="i in pages" :key="i" :value="i - 1">子图 {{ i }} / {{ pages }}</option>
      </select>
      <button
        class="textbtn"
        @click="
          downloadJson('graph-' + report.id, {
            id: report.id,
            parent: report.parent,
            graph: report.graph,
            changes: report.changes,
          })
        "
      >
        全量图谱
      </button>
    </div>
    <ForceGraph :graph="graph" title="片段证据子图" @choose="seek" />
    <details>
      <summary>
        全库 {{ report.graph.nodes.length }} 个节点 · {{ report.graph.edges.length }} 条关系　{{
          report.parent ? '版本变化' : '首个版本'
        }}
      </summary>
      <p>
        节点新增 {{ report.changes.added.length }}，更新 {{ report.changes.changed.length }}，移除
        {{ report.changes.removed.length }}。关系新增 {{ report.changes.edges_added }}，移除
        {{ report.changes.edges_removed }}。
      </p>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>来源</th>
              <th>关系</th>
              <th>目标</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="([a, b, l], i) in graph.links" :key="i">
              <td>{{ graph.nodes[a].name }} {{ graph.nodes[a].value }}</td>
              <td>{{ l }}</td>
              <td>{{ graph.nodes[b].name }} {{ graph.nodes[b].value }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </section>
</template>
<style scoped>
.tablebox {
  max-height: 340px;
  overflow: auto;
  margin: 1rem 0;
}
.selected {
  background: #eaf6f5;
}
td button {
  white-space: nowrap;
}
</style>
