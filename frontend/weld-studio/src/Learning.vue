<script setup>
import { computed, ref, watch } from 'vue'
import {
  studio,
  sample,
  useRecord,
  trackId,
  axisScale,
  fmt,
  names,
  submit,
  usePlayback,
  csv,
  downloadJson,
  url,
} from './research.js'
import { series, channels } from './paper.js'
import { decode } from './spline.js'
import Picker from './Picker.vue'
import Scrubber from './Scrubber.vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import Encoding from './Encoding.vue'
import SpatialPlot from './SpatialPlot.vue'
const props = defineProps({ page: String })
const { data: d, error } = useRecord('prediction', () => ({ id: trackId.value, model: studio.model }))
const channel = ref(1),
  task = ref(''),
  upload = ref(''),
  msg = ref(''),
  cam = ref('iso')
const count = computed(() => d.value?.reference.length || 0),
  duration = computed(() => d.value?.duration || 0)
const clock = usePlayback(count, duration)
const t = computed(() => clock.frame.value)
const point = computed(() => d.value?.reference[t.value])
const phase = computed(() =>
  point.value[0] < d.value.region[0]
    ? '进入前'
    : point.value[0] > d.value.region[1]
      ? '离开后'
      : '变化段',
)
const len = computed(() => d.value.seam_mm)
const decoded = computed(() => decode(d.value.controls, d.value.mask, 8 * (count.value - 1) + 1))
const vectors = computed(() =>
  [...d.value.tokens, ...(d.value.language_state ? [d.value.language_state] : [])].map((row, i) => ({
    row,
    name: ['接头几何', '工件条件', '经验响应', '运动特征', '融合状态'][i],
  })),
)
const embedding = computed(() =>
  vectors.value.slice(0, d.value.tokens.length).map(({ name, row }, i) => ({
    title: name,
    xlabel: 'Embedding dimension',
    ylabel: 'Activation',
    integer: true,
    lines: [
      series(
        name,
        row.map((v, j) => [j + 1, v]),
        i,
        { dash: '', dots: true, width: 1.9, r: 2.3 },
      ),
    ],
  })),
)
const coefficient = computed(() => {
  const k = channel.value,
    scale = axisScale(k, len.value)
  const U = k < 3 ? 'mm' : '°'
  const unit = k === 0 ? 'Δs / mm' : ['', 'd', 'h', 'α', 'β'][k] + ' / ' + U
  const c = d.value.controls
  const mid = Math.floor(c.length / 2)
  const points = c.map((p, i) => [i + 1, p[k] * scale])
  const basis = decoded.value.details
  return [
    {
      title: k === 0 ? '纵向修正系数' : names[k] + '系数',
      xlabel: 'Control index',
      ylabel: unit,
      lines: [series('系数', points, 0, { dots: true, width: 2.1, r: 2.6 })],
    },
    {
      title: '中部四个三次基函数',
      xlabel: 'Relative time',
      ylabel: 'Basis weight',
      domain: [(mid - 5) / (c.length - 3), (mid + 2) / (c.length - 3)],
      lines: [mid - 2, mid - 1, mid, mid + 1].map((j, i) =>
        series(
          'B' + (j + 1),
          basis.map((v) => [v.t, v.b[j]]),
          i,
        ),
      ),
    },
  ]
})
const panels = computed(() => {
  const r = {
    q: decoded.value.q,
    duration: duration.value,
    length: len.value,
    name: '连续解码',
    style: 0,
  }
  const raw = { ...r, q: d.value.reference, name: '离散采样', style: 1 }
  const pair = [r, raw]
  const xy = {
    title: '局部轨迹',
    xlabel: 'Longitudinal / L',
    ylabel: 'Transverse / L',
    lines: pair.map((z) =>
      series(
        z.name,
        z.q.map((p) => p.slice(0, 2)),
        z.style,
      ),
    ),
  }
  const a = [xy, ...channels(pair).filter((_, k) => d.value.mask[k])]
  for (const row of a) {
    Object.assign(row.lines[1], {
      onlyDots: true,
      r: 2.7,
      data: row.lines[1].data.filter((p, i) => i % 4 === 0),
    })
  }
  return a
})
const space = computed(() => [
  series(
    '模型参考',
    decoded.value.q.map((p) => p.slice(0, 3).map((x) => x * len.value)),
    0,
    { width: 2.75 },
  ),
])
watch(d, (v) => {
  clock.stop()
  if (v) {
    task.value = v.kind === 'simulation' && !v.custom_image ? '' : v.instruction
    clock.frame.value = Math.floor(count.value / 2)
    upload.value = ''
    if (!v.mask[channel.value]) channel.value = 0
  }
})
function exportCsv() {
  csv(d.value.id, [
    'time_s,s_mm,lateral_mm,height_mm,work_rad,travel_rad'.split(','),
    ...d.value.reference.map((q, i) => [
      (i * d.value.duration) / (count.value - 1),
      ...q.map((x, j) => (x == null ? null : j < 3 ? x * len.value : x)),
    ]),
  ])
}
async function chooseImage(event) {
  const file = event.target.files[0]
  msg.value = ''
  upload.value = ''
  if (!file) return
  if (file.size > 1450000) {
    msg.value = '请使用小于 1.45 MB 的图片'
    event.target.value = ''
    return
  }
  const reader = new FileReader()
  reader.onload = () => (upload.value = reader.result)
  reader.readAsDataURL(file)
}
async function generate() {
  msg.value = ''
  const s = sample.value
  try {
    await submit({
      job: 'generate',
      model: studio.model,
      id: s.id,
      geometry: s.geometry,
      condition: s.condition,
      length: s.seam_mm,
      left: s.region[0],
      right: s.region[1],
      image: upload.value ? upload.value.split(',')[1] : null,
      instruction: task.value,
    })
  } catch (e) {
    msg.value = e.message
  }
}
</script>
<template>
  <Picker model />
  <p class="error" v-if="error">{{ error }}</p>
  <template v-if="d">
    <section v-if="props.page === 'encoding'" id="encoding">
      <div v-if="d.custom_image || d.kind !== 'simulation'" class="double inputview">
        <figure>
          <img alt="模型输入工件" :src="url('image', { id: d.custom_image ? d.id : d.image_id })" />
        </figure>
        <div>
          <h3>任务指令</h3>
          <p>{{ d.instruction }}</p>
        </div>
      </div>
      <Encoding :row="d" />
      <Pane v-if="d.tokens?.length" title="各类关系的嵌入分量" :name="d.id + '-embedding'" graphic>
        <Plate :panels="embedding" :columns="2" :legend="false" />
      </Pane>
      <details v-if="d.tokens?.length">
        <summary>嵌入矩阵数值</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>维度</th>
                <th v-for="p in vectors">{{ p.name }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(_, i) in d.tokens[0]">
                <td>{{ i + 1 }}</td>
                <td v-for="p in vectors">{{ fmt(p.row[i], 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </section>
    <template v-else>
      <details v-if="studio.overview.can_generate">
        <summary>自定义图像推理</summary>
        <label>任务指令<textarea v-model="task" rows="2" maxlength="320"></textarea></label>
        <label
          >工件图片<input type="file" accept="image/png,image/jpeg,image/webp" @change="chooseImage"
        /></label>
        <img v-if="upload" class="uploaded" :src="upload" alt="待输入模型的工件图像" />
        <div class="controls">
          <button
            class="primary"
            @click="generate"
            :disabled="
              !!studio.busy ||
              !studio.overview.can_generate ||
              !task.trim() ||
              (!upload && d.kind === 'simulation')
            "
          >
            运行 Fast-RUA</button
          ><span>{{ studio.model }}</span>
        </div>

        <p v-if="msg" class="error">{{ msg }}</p>
      </details>
      <section id="decode">
        <div class="stats">
          <span
            >控制点 <b>{{ d.controls.length }}</b></span
          ><span
            >轨迹采样 <b>{{ count }}</b></span
          ><span
            >时长 <b>{{ fmt(duration, 3) }} s</b></span
          >
        </div>

        <Pane title="控制系数及局部基函数" :name="d.id + '-spline-' + channel" graphic>
          <template #tools
            ><select v-model.number="channel" aria-label="样条通道">
              <option v-for="(s, i) in names" :value="i" :disabled="!d.mask[i]">{{ s }}</option>
            </select></template
          >
          <Plate :panels="coefficient" :columns="2" :legend="false" />
        </Pane>
        <details>
          <summary>全部控制系数和时间参数</summary>
          <button class="textbtn" @click="downloadJson(d.id, d)">完整模型输出</button>
          <div class="tablebox">
            <table>
              <thead>
                <tr>
                  <th>序号</th>
                  <th>推进修正 / L</th>
                  <th>横向 / L</th>
                  <th>法向 / L</th>
                  <th>工作角 / rad</th>
                  <th>前进角 / rad</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(row, i) in d.controls">
                  <td>{{ i + 1 }}</td>
                  <td v-for="(x, j) in row">{{ d.mask[j] ? fmt(x, 6) : '—' }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <section id="prediction" class="chapter">
        <Pane title="局部连续参考轨迹" :name="d.id + '-ref'" graphic>
          <template #tools><button class="textbtn" @click="exportCsv">CSV</button></template>
          <Plate :panels="panels" />
        </Pane>
        <Pane
          v-if="d.mask.slice(0, 3).every(Boolean)"
          title="局部坐标系中的三维参考"
          :name="d.id + '-local'"
          graphic
        >
          <template #tools
            ><div class="seg">
              <button
                v-for="(txt, k) in { iso: '三维', top: 's–d', front: 's–h', side: 'd–h' }"
                :aria-pressed="cam === k"
                @click="cam = k"
              >
                {{ txt }}
              </button>
            </div></template
          >
          <SpatialPlot
            :key="cam"
            :mode="cam"
            :traces="space"
            :index="8 * t"
            :axes="['s (mm)', 'd (mm)', 'h (mm)']"
          />
          <Scrubber :clock="clock" :duration="duration" :count="count" :phase="phase" />
          <template #caption
            ><div class="split">
              <span
                >局部位置　{{
                  point
                    .slice(0, 3)
                    .map((x) => fmt(x * len))
                    .join(' / ')
                }}
                mm</span
              ><span
                >工作角 {{ point[3] == null ? '—' : fmt((point[3] * 180) / Math.PI) }}°　前进角
                {{ point[4] == null ? '—' : fmt((point[4] * 180) / Math.PI) }}°</span
              >
            </div></template
          >
        </Pane>
      </section>
    </template>
  </template>
</template>
<style scoped>
.inputview {
  grid-template-columns: minmax(0, 0.97fr) minmax(0, 1.03fr);
  align-items: center;
  margin: 24px 0;
}
.inputview img {
  width: 100%;
  max-height: 305px;
  object-fit: contain;
  background: #f4f6f7;
}
.uploaded {
  display: block;
  max-width: 60%;
  max-height: 240px;
}
h3 {
  font-weight: 600;
  font-size: 18px;
}
.given p {
  margin: 4px 0 14px;
}
@media (max-width: 700px) {
  .inputview {
    grid-template-columns: 1fr;
  }
}
</style>
