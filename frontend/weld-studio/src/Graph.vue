<script setup>
import { computed, ref } from 'vue'
import {
  studio,
  sample,
  condition,
  primitives,
  fields,
  stageTitle,
  fmt,
  url,
  signed,
  method,
  select,
  useRecord,
  downloadJson,
} from './research.js'
import Pane from './Pane.vue'
import ForceGraph from './ForceGraph.vue'
import Process from './Process.vue'
import Picker from './Picker.vue'
import Plate from './Plate.vue'
import { series, channels } from './paper.js'

const { data: p, error } = useRecord('pair', () => ({ id: studio.selected }))
const feature = ref(1),
  metric = ref('prior'),
  allEdges = ref(false)
const graph = computed(() => p.value?.graph)
const source = computed(() => p.value.samples[sample.value.side === 'A' ? 0 : 1])
const priorName = computed(() => (source.value.side === 'A' ? 'A 局部变化' : 'B − A'))
const priorValues = computed(() =>
  graph.value.delta.map((x, k) => (graph.value.support[k] > 0 ? x : null)),
)
const values = computed(() => (metric.value === 'prior' ? priorValues.value : p.value.relation.delta))
const relationLabels = {
  presents: '呈现',
  applies_in: '作用',
  triggers: '触发',
  modulates: '调节',
  measured_by: '量化',
  changes: '改变',
}
const nodes = computed(() =>
  graph.value.nodes.map(([kind, value], i) => {
    const label =
      [
        studio.overview.geometry[source.value.geometry],
        condition[source.value.condition],
        '变化区间',
        '操作经验',
      ][i] || (kind === 'feature' ? fields[i - 9] : primitives[value])
    const anchor = [
      [81, 110],
      [206, 221],
      [88, 380],
      [410, 285],
      [531, 89],
      [690, 156],
      [735, 300],
      [615, 404],
      [362, 428],
      [331, 57],
      [730, 48],
      [911, 119],
      [908, 315],
      [814, 488],
      [496, 501],
      [215, 504],
    ][i]
    const a = i >= 9 ? values.value[i - 9] : null
    return {
      kind,
      label,
      name: label,
      value: a != null ? signed(a, 3) : null,
      r: i === 3 ? 51 : 43,
      anchor,
      title:
        i >= 9
          ? '训练组变化 ' +
            signed(priorValues.value[i - 9], 6) +
            '，当前配对差分 ' +
            signed(p.value.relation.delta[i - 9], 6)
          : i === 3
            ? '依据 ' + graph.value.count + ' 对训练示范归纳。'
            : label + ' · ' + source.value.id,
    }
  }),
)
const force = computed(() => ({
  nodes: nodes.value,
  links: graph.value.edges
    .filter((x) => allEdges.value || x[1] !== 'changes')
    .map(([a, k, b]) => [a, b, relationLabels[k]]),
  initial: 3,
}))
function focus(i) {
  if (i >= 9) feature.value = i - 9
  else if (i >= 4)
    feature.value = graph.value.edges.find(([from, type]) => from === i && type === 'measured_by')[2] - 9
}
const paired = computed(() => {
  const rows = p.value.samples.map((v) => ({
    name: v.side + ' · ' + condition[v.condition],
    q: v.q,
    duration: v.duration,
    length: v.seam_mm,
    style: v.side === 'A' ? 0 : 1,
  }))
  const xy = {
    title: '局部轨迹',
    xlabel: 'Longitudinal / L',
    ylabel: 'Transverse / L',
    lines: rows.map((r) =>
      series(
        r.name,
        r.q.map((x) => x.slice(0, 2)),
        r.style,
      ),
    ),
  }
  return [xy, ...channels(rows).filter((_, k) => p.value.samples.every((r) => r.mask[k]))]
})
const focusLabel = computed(() => fields[feature.value])
const steps = ['before', 'during', 'after']
</script>

<template>
  <h1>配对示范的经验归纳</h1>
  <Process
    lead="分离接头改变引起的局部动作调整，为生成模型提供可解释的经验关系。"
    problem="焊工的动作习惯不同。单独比较两次动作，容易把个体差异误当成工况响应。"
    :steps="[
      ['paired', '成对输入'],
      ['align', '阶段对齐'],
      ['phase', '局部差分'],
      ['knowledge-graph', '经验图谱'],
    ]"
  />
  <section id="paired">
    <h2>01　同一操作者的两次示范</h2>
    <p>选取同一接头的基准 A 和变化 B。现有视频缺少同条件配对，以下使用明确标注的仿真样例。</p>
    <Picker pair />
  </section>
  <p v-if="error" class="error">{{ error }}</p>
  <template v-if="p">
    <div class="double">
      <figure v-for="s in p.samples">
        <img
          style="width: 100%; max-height: 226px; object-fit: contain; background: white"
          :src="url('image', { id: s.id })"
          :alt="s.description"
        />
        <figcaption>{{ s.side }} · {{ condition[s.condition] }}　{{ s.description }}</figcaption>
      </figure>
    </div>
    <section class="chapter" id="align">
      <h2>02　按变化区间对齐时序</h2>
      <div class="timeline" v-for="v in p.samples" :key="v.side">
        <b>{{ v.side }}</b>
        <button
          v-for="(e, j) in v.events"
          :key="e.phase"
          :class="{ during: j === 1 }"
          :style="{ flex: e.end - e.start + ' 1 0' }"
          :title="stageTitle[e.phase]"
          @click="select(v.id)"
        >
          {{ stageTitle[e.phase] }} <span>{{ fmt(e.start, 1) }}–{{ fmt(e.end, 1) }} s</span>
        </button>
      </div>
      <p class="caption">
        {{ sample.operator }} · {{ p.relation.pair }}。{{
          sample.kind === 'simulation'
            ? '缺少同条件的人类配对示范，本图使用仿真配对。'
            : '来自已配准的人类示范。'
        }}
        <a href="#experience">查看视频证据 →</a>
      </p>
    </section>
    <section class="chapter" id="phase">
      <h2>03　计算局部差分</h2>
      <p>先计算变化段相对前后两段均值的偏移，再用 B 减 A。正值代表该特征相对增加，负值代表相对减少。</p>
      <Pane title="工况变化前后的局部动作" :name="p.relation.pair + '-conditions'" graphic>
        <Plate :panels="paired" />
        <template #caption
          >图 (a) 以接头长度 L
          归一化。各通道沿原始时间轴展开，位移按工件长度换算。仅绘制两次示范均可观测的通道。</template
        >
      </Pane>
      <div class="controls">
        <label
          >查看局部差分<select aria-label="运动特征" v-model.number="feature">
            <option v-for="(s, i) in fields" :key="s" :value="i">{{ s }}</option>
          </select></label
        >
      </div>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>{{ focusLabel }}</th>
              <th v-for="k in steps" :key="k">{{ stageTitle[k] }}</th>
              <th>局部变化</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="v in p.samples" :key="v.side">
              <td>{{ v.side }} · {{ condition[v.condition] }}</td>
              <td v-for="k in steps" :key="k">{{ fmt(v.features[k][p.features[feature]], 5) }}</td>
              <td>{{ signed(p.relation[v.side][feature], 5) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="caption">
        推进量和位移按接头长度归一化，时间按单次示范归一化，角度为弧度。频率、停留和幅度由相应区间内的运动估计。
      </p>
    </section>
    <section class="chapter" id="knowledge-graph">
      <h2>04　归纳操作经验</h2>
      <p>
        当前选择 {{ source.side }}，图谱采用训练组「{{
          priorName
        }}」的中位数，排除当前操作者。切换到当前配对可直接查看这组示范的差分。
      </p>
      <div class="controls">
        <div class="seg">
          <button @click="metric = 'prior'" :aria-pressed="metric === 'prior'">训练组规律</button
          ><button @click="metric = 'pair'" :aria-pressed="metric === 'pair'">当前配对差分</button>
        </div>
        <label><input type="checkbox" v-model="allEdges" />展开直接关系</label>
      </div>
      <ForceGraph :graph="force" @choose="(n) => focus(n.index)" />
    </section>
    <section>
      <details>
        <summary>七项特征的差分和支持度</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>特征</th>
                <th>A 局部变化</th>
                <th>B 局部变化</th>
                <th>B − A</th>
                <th>训练中位数 · {{ priorName }}</th>
                <th>支持度</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(name, i) in fields" :key="name" :class="{ current: i === feature }">
                <td>
                  <button class="textbtn" @click="feature = i">{{ name }}</button>
                </td>
                <td
                  v-for="arr in [
                    p.relation.A,
                    p.relation.B,
                    p.relation.delta,
                    priorValues,
                    graph.support,
                  ]"
                >
                  {{ signed(arr[i], 5) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>
          局部变化 = 变化段 − (进入前 + 离开后) /
          2。支持度由示范数和差分离散程度计算。无观测的特征以短横线标记。训练组来源为
          {{ graph.sources.join('、') }}。
        </p>
      </details>
      <details>
        <summary>图谱节点、关系和原始证据</summary>
        <p>
          {{ graph.nodes.length }} 个节点，{{ graph.edges.length }} 条有向边。<a
            :href="method('download', { id: 'graphs' })"
            >全量图谱 ↓</a
          >　<a :href="method('download', { id: 'pairs' })">配对关系 ↓</a>　<button
            class="textbtn"
            @click="downloadJson(studio.selected, p)"
          >
            当前示范对 ↓
          </button>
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
              <tr v-for="[a, type, b] in graph.edges">
                <td>{{ nodes[a].label }}</td>
                <td>
                  {{
                    {
                      presents: '呈现',
                      applies_in: '作用于',
                      triggers: '触发',
                      modulates: '调节',
                      measured_by: '量化',
                      changes: '改变',
                    }[type]
                  }}
                </td>
                <td>{{ nodes[b].label }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-for="v in p.relation.evidence">
          <b>{{ v.id }}</b
          >　{{ v.description }} {{ v.reason }}
        </p>
      </details>
    </section>
    <div class="next"><a href="#learning">由本组经验生成参考轨迹 →</a></div>
  </template>
</template>
<style scoped>
.timeline {
  display: flex;
  align-items: center;
  gap: 3px;
  margin-bottom: 10px;
}
.timeline b {
  width: 25px;
}
.timeline button {
  background: #ecf2f6;
  border: 0;
  padding: 12px 0;
}
.timeline .during {
  background: #d5efea;
  color: #075f5d;
}
.timeline span {
  display: block;
}
@media (max-width: 560px) {
  .timeline span {
    font-size: 14px;
  }
}
</style>
