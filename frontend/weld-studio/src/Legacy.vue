<script setup>
import { onMounted, ref, computed, shallowRef } from 'vue'
import { studio, fmt, root } from './research.js'
import { groupInterval } from './studyMetrics.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'

const error = ref(''),
  replay = ref(null),
  source = ref('')
const paper = ref('WLD-F01'),
  data = shallowRef(null),
  trial = ref(0),
  group = ref('all')
const link = (kind, id) => root + 'research/' + kind + '?id=' + encodeURIComponent(id)
const download = (id) => link('download', id)
const selected = computed(() => data.value.trajectories[trial.value])
const scores = computed(() => {
  const d = data.value
  if (group.value === 'single') return selected.value.estimates.map((r) => r.errors)
  const i = d.scores.groups.indexOf(group.value)
  return i >= 0 ? d.scores.group_scores[i] : d.scores.mean
})
const uncertainty = computed(() =>
  data.value.methods.map((_, i) => groupInterval(data.value.scores.group_scores.map((g) => g[i][0]))),
)
const gain = (r) => (scores.value[0][0] > 0 ? fmt((1 - r[0] / scores.value[0][0]) * 100, 1) + '%' : '—')
const panels = computed(() => {
  const t = selected.value
  const cut = t.truth.length - t.estimates[0].tail.length
  return ['纵向位移', '横向位移'].map((title, j) => ({
    title,
    xlabel: 'Relative time / %',
    ylabel: j ? 'Transverse / L' : 'Longitudinal / L',
    marks: [(100 * cut) / (t.truth.length - 1)],
    lines: [
      series(
        '人工观测',
        t.truth.map((q, i) => [(100 * i) / (t.truth.length - 1), q[j]]),
      ),
      ...t.estimates.map((e, k) =>
        series(
          e.name,
          e.tail.map((q, i) => [(100 * (cut + i)) / (t.truth.length - 1), q[j]]),
          k + 1,
        ),
      ),
    ],
  }))
})
function play() {
  const c = data.value.clips.find((c) => c.id === selected.value.id)
  if (!c) {
    error.value = '当前片段未记录视频来源。'
    return
  }
  const available = data.value.sources.find((s) => s.asset === c.video)?.available
  replayClip(c, available)
}
function replayClip(c, available) {
  error.value = ''
  const [start, end] = c.range
  if (available) {
    source.value =
      '/fastrua/rl/research/video?id=' + encodeURIComponent(c.video) + '#t=' + start + ',' + end
    replay.value.showModal()
    return
  }
  const clip = studio.overview.clips.find(
    (v) => v.source_id === c.source && v.start <= start && v.end >= end,
  )
  if (!clip) {
    error.value = '本地数据包未包含该实验时段的完整视频。'
    return
  }
  studio.clip = clip.id
  studio.seek = { id: clip.id, time: start - clip.start }
  location.hash = 'experience'
}

onMounted(async () => {
  try {
    const response = await fetch(root + 'research/overview')
    if (!response.ok) throw new Error('无法读取视频轨迹实验记录')
    data.value = await response.json()
  } catch (e) {
    error.value = e.message
  }
})
</script>
<template>
  <p v-if="error" class="error" role="alert">{{ error }}</p>
  <template v-if="data">
    <p class="notation">
      {{ data.trajectories.length }} 段留出轨迹，来自 {{ data.scores.groups.length }} 部原片。用前
      {{ selected.truth.length - selected.estimates[0].tail.length }} 个点预测后
      {{ selected.estimates[0].tail.length }} 个点，以匀速外推为基线。
    </p>
    <div class="split">
      <h3>轨迹预测误差</h3>
      <select aria-label="误差汇总" v-model="group">
        <option value="all">来源等权</option>
        <option value="single">所选片段</option>
        <option v-for="k in data.scores.groups" :value="k">{{ k }}</option>
      </select>
    </div>
    <div class="tablebox">
      <table>
        <thead>
          <tr>
            <th>方法</th>
            <th>ADE / L</th>
            <th>FDE / L</th>
            <th>DTW / 40</th>
            <th>速差</th>
            <th v-if="group === 'all'">ADE 95% 区间</th>
            <th>ADE 改善率</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(row, i) in scores">
            <td>{{ data.methods[i] }}</td>
            <td v-for="v in row">{{ fmt(v, 4) }}</td>
            <td v-if="group === 'all'">
              {{ uncertainty[i]?.map((v) => fmt(v, 4)).join(' – ') || '—' }}
            </td>
            <td :class="{ decrease: i && row[0] > scores[0][0] }">{{ i ? gain(row) : '—' }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="finding" v-if="group === 'all'">
      按原片等权汇总。95% 区间来自来源级重采样，仅作描述。改善率为负表示误差高于匀速基线。
    </p>
    <Pane title="留出视频轨迹预测">
      <template #tools>
        <select v-model="paper" aria-label="选择论文图">
          <option value="WLD-F01">留出轨迹对照</option>
          <option value="WLD-F02">预测误差分布</option>
        </select>
        <a v-for="format in ['svg', 'pdf', 'png']" :href="download(paper + '.' + format)" download>{{
          format.toUpperCase()
        }}</a>
      </template>
      <img :src="link('figure', paper + '.svg')" alt="留出片段预测结果" class="published" />
      <template #caption>{{
        paper === 'WLD-F01'
          ? '实心点标记观测终点，比较留出轨迹与三种预测。'
          : '各方法在留出片段上的预测误差分布。'
      }}</template>
    </Pane>
    <Pane title="分量预测" graphic :name="selected.id + '-prediction'">
      <template #tools>
        <select aria-label="留出视频" v-model.number="trial">
          <option v-for="(t, i) in data.trajectories" :value="i">{{ t.id }}</option>
        </select>
        <button class="textbtn" @click="play">回看原片</button>
      </template>
      <Plate :panels="panels" :columns="2" />
      <template #caption
        >片段 {{ selected.id }}。虚线为外推起点，画面中的轨迹按片段尺度 L 归一化。</template
      >
    </Pane>
    <h3>单步动作分类</h3>
    <div class="tablebox">
      <table>
        <thead>
          <tr>
            <th>留出来源</th>
            <th>原始 4B</th>
            <th>LoRA</th>
            <th>准确率变化 / 百分点</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in data.pilot.groups">
            <td>{{ row.group }}</td>
            <td v-for="x in row.correct">{{ x }} / {{ row.n }}</td>
            <td>{{ fmt((100 * (row.correct[1] - row.correct[0])) / row.n, 1) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="stats">
      <span
        >原始模型 <b>{{ fmt(data.pilot.accuracy[0] * 100, 1) }}%</b></span
      ><span
        >恒定预测 <b>{{ fmt(data.pilot.constant * 100, 1) }}%</b></span
      ><span
        >LoRA <b>{{ fmt(data.pilot.accuracy[1] * 100, 1) }}%</b></span
      >
    </div>
    <div class="controls">
      <a
        v-for="(name, id) in { evaluation: '逐片段 CSV', report: '实验 JSON', figures: '全部论文图' }"
        :href="download(id)"
        download
        >{{ name }}</a
      >
    </div>
  </template>
  <dialog ref="replay" aria-label="实验片段回放" @close="source = ''">
    <div class="split">
      <h2>实验片段回放</h2>
      <button @click="replay.close()">关闭</button>
    </div>
    <video
      v-if="source"
      :src="source"
      controls
      autoplay
      muted
      playsinline
      style="display: block; width: auto; max-width: min(86vw, 960px); max-height: 72vh; margin: auto"
    ></video>
  </dialog>
</template>
<style scoped>
.published {
  display: block;
  width: 100%;
  max-height: 80vh;
  object-fit: contain;
}
dialog {
  border: 0;
}
dialog::backdrop {
  background: #112a3ac4;
}
</style>
