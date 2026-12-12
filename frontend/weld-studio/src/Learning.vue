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
  condition,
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
import Process from './Process.vue'
import SpatialPlot from './SpatialPlot.vue'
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
    task.value = v.instruction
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
  <h1>局部连续参考轨迹</h1>
  <Process
    lead="把图谱中的动作经验转化为一段有时长、有姿态的连续运枪轨迹。"
    problem="同一句操作指令可以对应不同的推进节奏和摆动幅度。需要让局部动作随工件条件变化。"
    :steps="[
      ['workpiece', '工件输入'],
      ['encoding', '经验编码'],
      ['decode', '样条解码'],
      ['prediction', '参考轨迹'],
    ]"
  />
  <section id="workpiece">
    <h2>01　确定工件和任务</h2>
    <Picker model />
    <p class="error" v-if="error">{{ error }}</p>
    <template v-if="d">
      <div class="double inputview">
        <figure>
          <img
            alt="本次模型使用的工件输入图像"
            :src="url('image', { id: d.custom_image ? d.id : d.image_id })"
          />
          <figcaption>
            {{ studio.overview.geometry[d.geometry] }} · {{ condition[d.condition] }} · {{ len }} mm
          </figcaption>
        </figure>
        <div class="given">
          <h3>任务指令</h3>
          <p>{{ d.instruction }}</p>
          <h3>经验来源</h3>
          <p>
            {{ d.graph.sources.length }} 名{{ d.kind === 'simulation' ? '仿真示范者' : '示范者' }}的
            {{ d.graph.count }} 对训练样本，变化区间为全长的
            {{ d.region.map((x) => fmt(x * 100, 1)).join('–') }}%。
          </p>
          <a href="#pairs">查看配对示范和经验图谱 →</a>
        </div>
      </div>
      <details>
        <summary>调整输入并生成新轨迹</summary>
        <label>任务指令<textarea v-model="task" rows="2" maxlength="320"></textarea></label>
        <label
          >工件图片<input type="file" accept="image/png,image/jpeg,image/webp" @change="chooseImage"
        /></label>
        <img v-if="upload" class="uploaded" :src="upload" alt="待输入模型的工件图像" />
        <div class="controls">
          <button
            class="primary"
            @click="generate"
            :disabled="!!studio.busy || !studio.overview.can_generate || !task.trim()"
          >
            运行 Fast-RUA</button
          ><span>{{ studio.model }}</span>
        </div>
        <p class="caption">使用当前示范对的工件长度、几何类型和变化区间。新结果独立保存，供仿真使用。</p>
        <p v-if="!studio.overview.can_generate">当前环境未挂载基础模型，可在 GPU 服务器运行新任务。</p>
        <p v-if="msg" class="error">{{ msg }}</p>
      </details>
    </template>
  </section>
  <template v-if="d">
    <section class="chapter" id="encoding">
      <h2>02　把操作经验编码到模型中</h2>
      <p>
        用两层关系图卷积汇总 {{ d.graph.nodes.length }} 个节点和
        {{
          d.graph.edges.length
        }}
        条有向关系。提取接头、条件、经验响应和动作特征四组向量，作为当前任务的经验输入。
      </p>
      <Encoding :row="d" />
      <details>
        <summary>训练阶段如何使用示范</summary>
        <p>
          示范轨迹提供位置、速度变化和时长监督。配对动作的七项特征差分提供额外监督，未观测到的维度不计入损失。图谱只从训练组提取，并排除当前示范者。
        </p>
        <p v-if="d.language_state">
          在 Fast-RUA 的第 27、31 号语言层对注意力的 Q、V 投影做秩 8 的 LoRA
          微调。语言输出投影后与工件图像特征相加，和四组图向量、变化区间一起输入轨迹头。
        </p>
        <a href="#training">查看微调数据和学习曲线 →</a>
      </details>
    </section>
    <section class="chapter" id="decode">
      <h2>03　从控制系数解码连续动作</h2>
      <p>
        轨迹头预测 {{ d.controls.length }} 组控制系数和 {{ fmt(duration, 3) }} s
        的总时长。变化区间内的系数由模型单独调整。每个时刻最多有 4 个相邻系数参与三次 B 样条计算。
      </p>
      <Pane title="控制系数及局部基函数" :name="d.id + '-spline-' + channel" graphic>
        <template #tools
          ><select v-model.number="channel" aria-label="样条通道">
            <option v-for="(s, i) in names" :value="i" :disabled="!d.mask[i]">{{ s }}</option>
          </select></template
        >
        <Plate :panels="coefficient" :columns="2" :legend="false" />
        <template #caption
          >图 (a) 的横轴表示系数序号。图 (b)
          为中部连续四个基函数的权重。纵向通道预测相对匀速推进的修正量，起止点修正为零。</template
        >
      </Pane>
      <details>
        <summary>全部控制系数和时间参数</summary>
        <button class="textbtn" @click="downloadJson(d.id, d)">完整模型输出 ↓</button>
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
      <h2>04　输出局部连续参考轨迹</h2>
      <Pane title="模型生成的局部运动" :name="d.id + '-ref'" graphic>
        <template #tools><button class="textbtn" @click="exportCsv">CSV ↓</button></template>
        <Plate :panels="panels" />
        <template #caption
          >实线按模型系数连续求值。空心圆来自保存的 {{ count }} 个采样点，每 4
          点显示一个。局部轴依次为推进方向、横向和工件法向。</template
        >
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
    <div class="next"><a href="#transfer">将当前参考轨迹映射到三维工件 →</a></div>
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
