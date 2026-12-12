<script setup>
import { ref, computed, shallowRef, watch, onBeforeUnmount } from 'vue'
import {
  studio,
  sample,
  trackId,
  simulate,
  fmt,
  fields,
  stageTitle,
  usePlayback,
  legend,
  url,
  request,
  csv,
} from './research.js'
import { series, projections, channels } from './paper.js'
import Picker from './Picker.vue'
import Pane from './Pane.vue'
import Scrubber from './Scrubber.vue'
import Plate from './Plate.vue'
import Process from './Process.vue'
import SpatialPlot from './SpatialPlot.vue'
const target = ref(sample.value.geometry),
  length = ref(sample.value.seam_mm),
  response = ref(0.65),
  seed = ref(71236)
const scene = shallowRef(),
  states = shallowRef([]),
  result = shallowRef(null),
  pending = ref(false),
  error = ref(''),
  cam = ref('iso')
let controller
const count = computed(() => scene.value?.scene.tip.length || 0),
  duration = computed(() => scene.value?.duration || 0)
const clock = usePlayback(count, duration)
const frame = computed(() => clock.frame.value)
const point = computed(() => states.value[frame.value])
const config = computed(() => ({
  id: trackId.value,
  model: studio.model,
  geometry: target.value,
  length: length.value,
  policy: studio.policy,
  seed: seed.value,
  response: response.value,
}))
async function run() {
  clock.stop()
  controller?.abort()
  const requestId = new AbortController()
  controller = requestId
  pending.value = true
  error.value = ''
  states.value = []
  result.value = null
  scene.value = null
  const rows = []
  try {
    if (!studio.policy) {
      scene.value = await request('scene', config.value, null, requestId.signal)
      error.value = '该模型还没有配套策略，当前只显示参考轨迹。'
    } else
      for await (const e of simulate(config.value, requestId.signal)) {
        if (controller !== requestId) return
        if (e.event === 'scene') scene.value = e.data
        if (e.event === 'state') rows.push(e.data)
        if (e.event === 'complete') result.value = e.data
      }
    if (!scene.value || controller !== requestId) return
    if (studio.policy && (!result.value || rows.length !== count.value)) throw Error('状态流未完成')
    states.value = rows
    clock.frame.value = count.value - 1
  } catch (e) {
    if (e.name !== 'AbortError') error.value = e.message
  } finally {
    if (controller === requestId) pending.value = false
  }
}
watch(trackId, () => {
  target.value = sample.value.geometry
  length.value = sample.value.seam_mm
})
watch(() => [trackId.value, studio.model, studio.policy], run, { immediate: true })
onBeforeUnmount(() => controller?.abort())
const refPanels = computed(() => {
  const s = scene.value
  return [
    [0, 1, '横向偏移', 'Longitudinal / L', 'Transverse / L'],
    [0, 2, '法向高度', 'Longitudinal / L', 'Height / L'],
  ].map(([x, y, title, xlabel, ylabel]) => ({
    title,
    xlabel,
    ylabel,
    marks: s.region,
    lines: [
      series(
        '模型参考',
        s.reference.map((p) => [p[x], p[y]]),
      ),
    ],
  }))
})
const traces = computed(() => {
  const a = scene.value.scene
  const lines = [
    series('接头中心线', a.root, 4, { width: 2.4 }),
    series('模型参考', a.tip, 0, { width: 3.3 }),
  ]
  if (states.value.length)
    lines.push(
      series(
        '仿真执行',
        states.value.map((r) => r.xyz),
        1,
        { width: 2.7 },
      ),
    )
  return lines
})
const corrections = computed(() => {
  const r = {
    name: '策略补偿',
    q: states.value.map((s) => s.compensation),
    length: scene.value.length,
    duration: duration.value,
    style: 1,
  }
  const a = channels([r]).map((row, k) => ({
    ...row,
    title: ['纵向补偿', '横向补偿', '法向补偿', '工作角补偿', '前进角补偿'][k],
    ylabel: 'Δ' + row.ylabel,
    lines: row.lines.map((l) => ({ ...l, dash: '', width: 2.55 })),
  }))
  return [
    ...a,
    {
      title: '跟踪误差',
      xlabel: 'Time / s',
      ylabel: '‖e‖ / mm',
      lines: [
        series(
          '位置误差',
          states.value.map((s) => [s.t, s.norm_mm]),
        ),
      ],
    },
  ]
})
const mapped = computed(() => [
  ...projections(traces.value),
  ...['X', 'Y', 'Z'].map((k, j) => ({
    title: k + ' 方向偏差',
    xlabel: 'Time / s',
    ylabel: 'Δ' + k + ' / mm',
    lines: [
      series(
        '偏差',
        states.value.map((s) => [s.t, s.error_mm[j]]),
        2,
        { hideLegend: true, dash: '', width: 2.45 },
      ),
    ],
  })),
])
const feedback = computed(() => states.value.map((s) => s.axis))
const methodName = computed(() => studio.history.policies.find((p) => p.name === scene.value?.policy))
function toCsv() {
  csv(result.value.run, [
    [
      'time_s',
      'ref_x_mm',
      'ref_y_mm',
      'ref_z_mm',
      'x_mm',
      'y_mm',
      'z_mm',
      'dx_mm',
      'dy_mm',
      'dz_mm',
      'norm_mm',
      'ds_mm',
      'dd_mm',
      'dh_mm',
      'dwork_rad',
      'dtravel_rad',
    ],
    ...states.value.map((r, i) => [
      r.t,
      ...scene.value.scene.tip[i],
      ...r.xyz,
      ...r.error_mm,
      r.norm_mm,
      ...r.compensation.map((v, j) => (j < 3 ? v * scene.value.length : v)),
    ]),
  ])
}
</script>
<template>
  <h1>三维执行轨迹 <span class="source">仿真</span></h1>
  <Process
    lead="将模型生成的局部动作迁移到目标工件，在运动中修正跟踪误差。"
    problem="工件曲率、尺寸和运动响应会同时改变工具路径，相同的位移指令难以复现原来的动作。"
    :steps="[
      ['target', '迁移输入'],
      ['mapping', '坐标映射'],
      ['policy', '运动补偿'],
      ['execution', '执行轨迹'],
    ]"
  />
  <section id="target">
    <h2>01　选择参考轨迹和目标工件</h2>
    <Picker model />
    <div class="controls">
      <label
        >目标工件<select v-model="target" @change="run">
          <option v-for="(label, k) in studio.overview.geometry" :value="k">{{ label }}</option>
        </select></label
      >
      <label>长度 / mm<input type="number" min="60" max="360" v-model.number="length" /></label>
      <button class="primary" :disabled="pending" @click="run">
        {{ pending ? '仿真计算中' : '重新仿真' }}
      </button>
    </div>
    <details>
      <summary>策略和仿真条件</summary>
      <div class="controls">
        <label
          >策略<select v-model="studio.policy">
            <option v-for="r in studio.history.policies" :value="r.name">
              {{ legend(r) }} · {{ r.seed }} · {{ r.iterations }} 轮
            </option>
          </select></label
        >
        <label
          >响应系数<input type="number" min=".4" max=".95" step=".01" v-model.number="response" /></label
        ><label>种子<input type="number" min="0" v-model.number="seed" /></label>
        <button @click="run" :disabled="pending">应用</button>
      </div>
      <p class="caption">位置、姿态和补偿来自一阶局部仿真模型。仿真只读取策略参数，不向实机发送指令。</p>
    </details>
    <p v-if="error" class="error">{{ error }}</p>
    <Pane v-if="scene" title="输入的局部参考轨迹" graphic :name="scene.source + '-initial'">
      <Plate :panels="refPanels" :columns="2" />
      <template #caption
        >{{ scene.source }} · {{ fmt(duration, 3) }} s ·
        {{ count }} 点。虚线标出原始工况的变化区间。目标为{{
          studio.overview.geometry[scene.geometry]
        }}，长度 {{ scene.length }} mm。</template
      >
    </Pane>
  </section>
  <template v-if="scene">
    <section id="mapping" class="chapter">
      <h2>02　按接头弧长建立局部坐标系</h2>
      <p>
        沿目标接头按纵向进度 s 取中心点 r(s)。将横向偏移 d 和高度 h 按工件长度 L
        换算为毫米，分别投影到横向单位向量 b 和表面法向 n 上。
      </p>
      <div class="equation">p(s) = r(s) + L d(s) b(s) + L h(s) n(s)</div>
      <Pane title="目标接头和模型参考的正交投影" graphic :name="scene.source + '-mapping'">
        <Plate :panels="projections(traces.slice(0, 2))" />
        <template #caption
          >三视图使用工件坐标系。角度通道确定工具轴的朝向，工件几何提供空间尺度。</template
        >
      </Pane>
    </section>
    <section id="policy" class="chapter" v-if="result">
      <h2>03　逐步计算残差补偿</h2>
      <p>
        策略读取前一步的跟踪偏差、参考增量和上一步补偿，再结合推进位置、响应系数及阶段标记，输出三个位移和两个姿态的修正量。
      </p>
      <Pane title="策略输出和位置误差" :name="result.run + '-feedback'" graphic>
        <Plate :panels="corrections" :legend="false" />
        <template #caption
          >{{ methodName ? legend(methodName) : '' }} · 响应系数 {{ scene.response }} · 随机种子
          {{
            scene.seed
          }}。蓝线表示施加到局部指令上的补偿，黑线表示仿真位置与参考位置之间的欧氏距离。</template
        >
      </Pane>
      <details v-if="scene.prior">
        <summary>经验特征的阶段反馈 · {{ scene.prior_ids.length }} 条训练示范</summary>
        <p>
          使用同源几何、同类条件的训练示范中位数评估各阶段动作。训练时该项进入回报，策略在执行时只读取运动状态。
        </p>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>阶段</th>
                <th v-for="f in fields">{{ f }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(p, i) in scene.prior">
                <td>{{ Object.values(stageTitle)[i] }}</td>
                <td v-for="x in p">{{ fmt(x, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="caption">
          位置和时间归一化，角度用弧度表示。来源为 {{ scene.prior_ids.join('、') }}。
        </p>
      </details>
    </section>
    <section id="execution" class="chapter" v-if="result">
      <h2>04　重建三维执行轨迹</h2>
      <Pane :name="result.run + '-xyz'" title="工件坐标系下的工具中心轨迹" graphic>
        <template #tools>
          <div class="seg">
            <button
              v-for="(txt, k) in { iso: '三维', top: 'XY', front: 'XZ', side: 'YZ' }"
              :aria-pressed="cam === k"
              @click="cam = k"
            >
              {{ txt }}
            </button>
          </div>
          <button class="textbtn" @click="toCsv">CSV ↓</button>
        </template>
        <SpatialPlot :traces="traces" :index="frame" :axis="feedback" :mode="cam" :key="cam" />
        <Scrubber :clock="clock" :count="count" :duration="duration" />
        <template #caption>
          <div v-if="point" class="split">
            <span>XYZ　{{ point.xyz.map((v) => fmt(v)).join(' / ') }} mm</span
            ><span
              >瞬时偏差 {{ fmt(point.norm_mm, 3) }} mm　平均偏差 {{ fmt(result.ade_mm, 3) }} mm</span
            >
          </div>
          短线表示工具轴方向。拖动旋转，双击复原。所有位置来自仿真反馈，尚无对应的实机测量。
        </template>
      </Pane>
      <Pane title="三视图和分轴跟踪误差" graphic :name="result.run + '-views'">
        <Plate :panels="mapped" />
        <template #caption
          >上排给出同一时刻序列在三个平面上的投影。下排为仿真位置减去参考位置的分量，仅对误差轴单独定标。</template
        >
      </Pane>
      <a :href="url('simulation', { id: result.run })">下载完整仿真记录 ↓</a>
      <details>
        <summary>执行状态表 · {{ states.length }} 点</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>时间 / s</th>
                <th>X / mm</th>
                <th>Y / mm</th>
                <th>Z / mm</th>
                <th>偏差 / mm</th>
                <th>探针相交</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in states" :class="{ current: r.step === frame }">
                <td>
                  <button class="textbtn" @click="clock.seek(r.step)">{{ fmt(r.t, 3) }}</button>
                </td>
                <td v-for="x in r.xyz">{{ fmt(x, 3) }}</td>
                <td>{{ fmt(r.norm_mm, 3) }}</td>
                <td>{{ r.probe ? '是' : '否' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary>机械臂名义位置可达性</summary>
        <p v-for="(r, name) in result.spatial">
          {{ name }}　{{ r.solved }} / {{ r.samples }} 点有位置解，最大回代误差
          {{ fmt(r.max_solved_error_mm, 5) }} mm。
        </p>
        <p class="caption">未加入实际手眼标定、工具姿态和完整机械臂碰撞模型。</p>
      </details>
    </section>
  </template>
  <div class="next"><a href="#experiments">查看独立实验 →</a></div>
</template>
<style scoped>
.equation {
  font:
    italic 22px/1.8 Georgia,
    'Times New Roman',
    serif;
  text-align: center;
  margin: 18px 0;
  overflow: auto;
}
h1 .source {
  vertical-align: middle;
  letter-spacing: 0;
}
</style>
