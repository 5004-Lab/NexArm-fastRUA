<script setup>
import { computed, ref, watch } from 'vue'
import { studio, useRecord, url, videoNo, fmt, downloadJson } from './research.js'
import { compareVideo } from './videoNumbers.js'
import { series } from './paper.js'
import Plate from './Plate.vue'
import Pipeline from './Pipeline.vue'
import Transcript from './Transcript.vue'
const { data, error, reload } = useRecord('dataset', () => ({}))
const detail = ref(false),
  filter = ref(''),
  video = ref(''),
  label = ref(''),
  current = ref(''),
  panel = ref('document')
const splits = { train: '训练', validation: '验证', review: '待复核', excluded: '剔除' }
const features = [
  ['advance', '推进速度', 'px/s'],
  ['amplitude', '摆动半幅', 'px'],
  ['frequency', '摆动频率', 'Hz'],
  ['dwell', '累计停留', 's'],
]
const usable = (r) => ['train', 'validation'].includes(r.split)
const rows = computed(() =>
  (data.value?.rows || [])
    .map((r) => ({ ...r, number: videoNo(r.video) }))
    .sort((a, b) => compareVideo(a, b) || a.index - b.index),
)
const sources = computed(() =>
  (data.value?.sources || [])
    .map((s) => ({ ...s, number: videoNo(s.id), samples: rows.value.filter((r) => r.video === s.id) }))
    .sort(compareVideo),
)
const accepted = computed(() => rows.value.filter(usable))
const classes = computed(() =>
  [...(data.value?.classes || []), ''].map((k) => {
    const items = accepted.value.filter((r) => !k || k === r.label)
    return {
      k,
      n: items.length,
      train: items.filter((r) => r.split === 'train').length,
      validation: items.filter((r) => r.split === 'validation').length,
    }
  }),
)
const filtered = computed(() =>
  rows.value.filter(
    (r) =>
      (!video.value || video.value === r.video) &&
      (!label.value || label.value === r.label) &&
      (!filter.value || (filter.value === 'usable' ? usable(r) : filter.value === r.split)),
  ),
)
const rowBox = ref()
const selected = computed(() => filtered.value.find((r) => r.id === current.value) || filtered.value[0])
watch(
  [rowBox, selected],
  () => {
    const box = rowBox.value,
      row = box?.querySelector('.picked')
    if (!row) return
    const dy = row.getBoundingClientRect().top - box.getBoundingClientRect().top
    if (dy < 40 || dy + row.offsetHeight > box.clientHeight)
      box.scrollTop += dy - (box.clientHeight - row.offsetHeight) / 2
  },
  { flush: 'post' },
)
const source = computed(() => sources.value.find((s) => s.id === selected.value?.video))
const code = (r) => r.number + ' / ' + String(r.index + 1).padStart(2, '0')
const plots = computed(() =>
  selected.value?.trace
    ? [
        {
          equal: true,
          xlabel: '推进位移 / px',
          ylabel: '横向位移 / px',
          lines: [
            series(
              '轨迹',
              selected.value.trace.map((p) => p.slice(1)),
            ),
          ],
        },
      ]
    : [],
)
function show(id = '', status = '', k = '', tab = 'document') {
  video.value = id
  filter.value = status
  label.value = k
  panel.value = tab
  current.value = (filtered.value.find(usable) || filtered.value[0])?.id
  detail.value = true
}
const sampleURL = computed(
  () => '?sample=' + selected.value.number + '-' + String(selected.value.index + 1).padStart(2, '0'),
)
function motion() {
  studio.clip = studio.motionId = selected.value.video
  studio.motionIndex = selected.value.index
  location.hash = 'trajectory/analysis'
}
watch(data, () => {
  if (!selected.value) return
  const item = rows.value.find((r) => r.video === studio.clip && usable(r)) || accepted.value[0]
  if (item) current.value = item.id
  const query = new URLSearchParams(location.search)
  const n = query.get('sample')
  const linked = rows.value.find((r) => r.number + '-' + String(r.index + 1).padStart(2, '0') === n)
  if (linked) {
    requestAnimationFrame(() =>
      document.querySelector('.result-head')?.scrollIntoView({ block: 'start' }),
    )
    show(linked.video)
    current.value = linked.id
  }
})
</script>
<template>
  <Teleport to="#dataset-tools">
    <div class="tools">
      <nav class="views" aria-label="数据集视图">
        <button :aria-pressed="!detail" @click="detail = false">构建概览</button>
        <button :aria-pressed="detail" @click="detail = true">样本明细</button>
      </nav>
      <a
        class="primary btn"
        v-if="accepted.length"
        :href="url('dataset-file', { id: data.version })"
        download
        >下载数据集 ZIP</a
      >
    </div>
  </Teleport>
  <p role="alert" v-if="error" class="error">{{ error }} <button @click="reload">重新加载</button></p>
  <p v-else-if="!data" role="status">正在整理样本…</p>
  <p v-else-if="!rows.length">暂无识别片段。<a href="#teaching">选择教学视频</a></p>
  <div v-else-if="!detail" class="overview workspace">
    <section class="dock flow">
      <div class="dock-title">
        <b>操作模式识别数据集</b><button class="textbtn" @click="reload">更新数据</button>
      </div>
      <div class="scroll">
        <table>
          <thead>
            <tr>
              <th>构建阶段</th>
              <th>处理内容</th>
              <th>输出</th>
              <th>查看</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>01　视频整理</th>
              <td>按原片去重，汇总语音、字幕和画面描述</td>
              <td>
                {{ sources.length }} 部视频，{{ sources.filter((s) => s.document.length).length }}
                份文稿
              </td>
              <td><button class="textbtn" @click="show()">完整文稿</button></td>
            </tr>
            <tr>
              <th>02　片段筛选</th>
              <td>检查轨迹有效性和自动标签一致性</td>
              <td>{{ rows.length }} 段中保留 {{ accepted.length }} 段</td>
              <td><button class="textbtn" @click="show('', '', '', 'trace')">筛选明细</button></td>
            </tr>
            <tr>
              <th>03　训练划分</th>
              <td>每段重采样为 {{ data.steps }} 个二维点，按原视频分组</td>
              <td>训练 {{ data.counts.train || 0 }} 段，验证 {{ data.counts.validation || 0 }} 段</td>
              <td>
                <button class="textbtn" @click="show('', 'usable', '', 'trace')">训练样本</button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
    <section class="dock">
      <div class="dock-title"><b>视频索引</b><a href="#teaching">教学视频库</a></div>
      <div class="scroll">
        <table class="numeric">
          <thead>
            <tr>
              <th>视频编号</th>
              <th>片段</th>
              <th>训练</th>
              <th>验证</th>
              <th>待复核</th>
              <th>剔除</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="s in sources" :key="s.id" @click="show(s.id)">
              <td>
                <button class="textbtn">{{ s.number }}</button>
              </td>
              <td>{{ s.samples.length }}</td>
              <td v-for="(_, key) in splits" :key="key">
                {{ s.samples.filter((r) => r.split === key).length }}
              </td>
            </tr>
          </tbody>
          <tfoot>
            <tr>
              <th>合计</th>
              <td>{{ rows.length }}</td>
              <td v-for="(_, key) in splits" :key="key">{{ data.counts[key] || 0 }}</td>
            </tr>
          </tfoot>
        </table>
      </div>
    </section>
    <section class="dock">
      <div class="dock-title"><b>操作模式分布</b><span>自动标签 · 单位为段</span></div>
      <div class="scroll">
        <table class="numeric">
          <thead>
            <tr>
              <th>操作模式</th>
              <th>训练</th>
              <th>验证</th>
              <th>合计</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="c in classes" :key="c.k" @click="show('', 'usable', c.k, 'trace')">
              <td>
                <button class="textbtn">{{ data.labels[c.k] || '合计' }}</button>
              </td>
              <td>{{ c.train }}</td>
              <td>{{ c.validation }}</td>
              <td>{{ c.n }}</td>
            </tr>
          </tbody>
        </table>
        <div class="key"><i></i>训练<i></i>验证</div>
        <div class="chart" v-for="c in classes.slice(0, -1)" :key="c.k">
          <span>{{ data.labels[c.k] }}</span>
          <div>
            <i
              v-for="key in ['train', 'validation']"
              :key="key"
              :style="{
                width: (c[key] / Math.max(1, ...classes.slice(0, -1).map((s) => s.n))) * 100 + '%',
              }"
            ></i>
          </div>
          {{ c.n }}
        </div>
      </div>
    </section>
  </div>
  <div v-else class="detail workspace">
    <section class="dock list">
      <div class="dock-title">
        <b>样本索引 · {{ filtered.length }} 段</b
        ><button class="textbtn" @click="show()">重置筛选</button>
      </div>
      <div class="filters">
        <select aria-label="视频编号" v-model="video">
          <option value="">全部视频</option>
          <option v-for="s in sources" :key="s.id" :value="s.id">{{ s.number }}</option>
        </select>
        <select aria-label="操作模式" v-model="label">
          <option value="">全部操作模式</option>
          <option v-for="k in data.classes" :key="k" :value="k">{{ data.labels[k] }}</option>
        </select>
        <select aria-label="划分" v-model="filter">
          <option value="">全部样本</option>
          <option value="usable">训练和验证</option>
          <option v-for="(name, key) in splits" :key="key" :value="key">{{ name }}</option>
        </select>
      </div>
      <div class="scroll" :key="video + filter + label" ref="rowBox">
        <table>
          <thead>
            <tr>
              <th>视频 / 片段</th>
              <th>起点 / s</th>
              <th>自动标签</th>
              <th>划分</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="r in filtered"
              :key="r.id"
              :class="{ picked: r === selected }"
              @click="current = r.id"
            >
              <td>
                <button class="textbtn">{{ code(r) }}</button>
              </td>
              <td>{{ fmt(r.start, 1) }}</td>
              <td>{{ data.labels[r.label] }}</td>
              <td>{{ splits[r.split] }}</td>
            </tr>
          </tbody>
        </table>
        <p v-if="!selected" class="empty">没有符合条件的样本</p>
      </div>
    </section>
    <template v-if="selected">
      <section class="dock preview">
        <div class="dock-title">
          <b>{{ code(selected) }}　{{ fmt(selected.start) }} – {{ fmt(selected.end) }} s</b>
          <button class="textbtn" @click="downloadJson(code(selected).replace(' / ', '-'), selected)">
            导出 JSON
          </button>
        </div>
        <div class="media">
          <video
            :key="selected.id"
            :src="url('video', { id: source.id }) + '#t=' + selected.start + ',' + selected.end"
            controls
            preload="metadata"
            playsinline
            :aria-label="'片段 ' + code(selected)"
          ></video>
          <div class="info">
            <b>{{ data.labels[selected.label] }} · {{ splits[selected.split] }}</b>
            <span>{{ selected.reason }}</span>
            <span v-if="usable(selected)">输入 {{ data.steps }} × 2　类别 y = {{ selected.y }}</span>
            <button v-if="selected.trace" class="textbtn" @click="motion">查看时序特征</button>
            <a :href="sampleURL + '#net/analysis'">图谱</a>
            <a v-if="selected.split === 'validation'" :href="sampleURL + '#learning/analysis'">预测</a>
          </div>
        </div>
      </section>
      <section class="dock reading">
        <div class="dock-title">
          <b>视频 {{ source.number }}</b>
          <nav class="views" aria-label="样本内容">
            <button :aria-pressed="panel === 'document'" @click="panel = 'document'">完整文稿</button>
            <button :aria-pressed="panel === 'trace'" @click="panel = 'trace'">片段轨迹</button>
          </nav>
        </div>
        <Transcript v-if="panel === 'document'" :source="source" :number="source.number" />
        <div class="scroll" v-else-if="plots.length">
          <table>
            <thead>
              <tr>
                <th v-for="[k, name, unit] in features" :key="k">{{ name }} / {{ unit }}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td v-for="[k] in features" :key="k">{{ fmt(selected.features?.[k]) }}</td>
              </tr>
            </tbody>
          </table>
          <Plate :panels="plots" label="片段操作轨迹" :legend="false" />
        </div>
        <p v-else class="empty">{{ selected.reason || '没有有效轨迹' }}</p>
      </section>
    </template>
  </div>
  <Pipeline
    v-if="data && rows.length"
    :data="data"
    :selected="selected"
    :source="source"
    :detail="detail"
  />
</template>
<style scoped>
.tools,
.filters {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.tools .btn {
  text-decoration: none;
}
.workspace {
  height: var(--page-h);
  display: grid;
  gap: 14px;
  grid-template-columns: minmax(0, 1.1fr) minmax(0, 1fr);
  grid-template-rows: auto minmax(0, 1fr);
  container-type: inline-size;
}
.flow {
  grid-column: 1/-1;
}
.dock {
  min-height: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}
.dock-title {
  flex: none;
}
.dock-title span {
  color: var(--muted);
}
.scroll {
  min-height: 0;
  overflow: auto;
  flex: 1;
}
table {
  width: 100%;
}
th,
td {
  padding: 9px 14px;
  font-size: 15px;
}
td button.textbtn {
  padding: 0;
  font-size: 15px;
}
th {
  color: var(--navy);
}
tbody th {
  position: static;
  font-weight: 600;
  background: none;
}
.numeric :is(td, th):not(:first-child) {
  text-align: right;
}
tfoot :is(th, td) {
  position: static;
  background: #f1f6fa;
  font-weight: 600;
}
tbody tr {
  cursor: pointer;
}
.flow tr {
  cursor: auto;
}
tbody tr.picked td {
  background: #e1f1ff;
}
.picked td:first-child {
  box-shadow: inset 3px 0 var(--blue);
}
.key {
  align-items: center;
  display: flex;
  gap: 6px;
  justify-content: end;
  padding: 12px 22px 6px;
}
i {
  background: #0072bd;
  display: inline-block;
  height: 12px;
  width: 16px;
}
i + i {
  background: #d95319;
  margin-left: 0;
}
.chart {
  display: grid;
  align-items: center;
  grid-template-columns: 78px 1fr 26px;
  gap: 12px;
  padding: 3px 22px;
  font-size: 15px;
  text-align: right;
}
.chart div {
  display: flex;
  border-left: 1px solid #adbccc;
  padding: 6px 0;
}
.detail {
  grid-template-columns: minmax(418px, 0.86fr) minmax(0, 1.14fr);
  grid-template-rows: var(--sample-rows);
}
.list {
  grid-row: 1/3;
}
.filters {
  padding: 10px 12px;
  border-bottom: 1px solid var(--line);
}
.filters select {
  flex: 1 1 100px;
  min-width: 0;
}
.media {
  display: flex;
  min-height: 0;
  flex: 1;
  align-items: center;
  padding: 10px 16px;
  gap: 18px;
  container-type: size;
}
video {
  width: auto;
  max-width: 55%;
  max-height: 100%;
  object-fit: contain;
}
.info {
  flex: 1;
  display: grid;
  align-content: safe center;
  gap: 10px;
  max-height: 100%;
  overflow: auto;
}
.info button {
  text-align: left;
}
.info span,
.empty {
  color: var(--muted);
}
.empty {
  padding: 18px;
}
.reading :deep(.paper-plate svg) {
  width: 100%;
  max-height: calc(0.5 * var(--page-h) - 150px);
  display: block;
}
@container (max-width:1050px) {
  :is(th, td) {
    padding: 8px;
    font-size: 14px;
  }
  .chart {
    padding: 1px 12px;
  }
}
@media (max-height: 850px) and (min-width: 1241px) {
  .overview :is(th, td) {
    padding-block: 6px;
  }
  .chart {
    padding-block: 0;
  }
  .chart div {
    padding: 4px 0;
  }
  .key {
    padding-block: 6px;
  }
}
@media (max-height: 755px) and (min-width: 1241px) {
  .overview :is(th, td) {
    padding-block: 4px;
  }
  .overview .dock-title {
    min-height: 42px;
  }
  .chart {
    font-size: 14px;
  }
}
@media (max-width: 1240px) {
  .workspace {
    height: auto;
    grid-template-columns: 100%;
    grid-template-rows: auto;
  }
  .flow td {
    white-space: normal;
    min-width: 100px;
  }
  .list {
    height: 370px;
  }
  .preview {
    height: 350px;
  }
  .reading {
    height: 420px;
  }
  .dock {
    grid-column: 1;
    grid-row: auto;
  }
}
@media (max-width: 520px) {
  .flow tr {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    padding: 8px;
    align-items: center;
    border-bottom: 1px solid var(--line);
  }
  .flow thead {
    display: none;
  }
  .flow tbody th,
  .flow td:nth-child(2) {
    grid-column: span 2;
  }
  .flow td,
  .flow tbody th {
    padding: 2px;
    background: transparent !important;
  }
  .tools :is(button, a) {
    padding-inline: 10px;
  }
  .media {
    gap: 10px;
    padding: 8px;
  }
  .media video {
    max-width: 46%;
  }
  .info {
    font-size: 14px;
  }
}
</style>
