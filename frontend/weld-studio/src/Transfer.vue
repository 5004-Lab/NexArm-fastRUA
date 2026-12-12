<script setup>
import { ref, computed, watch } from 'vue'
import {
  studio,
  sample,
  trackId,
  useRecord,
  fmt,
  fields,
  stageTitle,
  usePlayback,
  legend,
  url,
  csv,
} from './research.js'
import { series, projections, channels } from './paper.js'
import Picker from './Picker.vue'
import Pane from './Pane.vue'
import Scrubber from './Scrubber.vue'
import Plate from './Plate.vue'
import SpatialPlot from './SpatialPlot.vue'
const props = defineProps({ page: String })
const playback = props.page === 'execution'
const cam = ref('iso')
const target = ref(sample.value.geometry),
  length = ref(sample.value.seam_mm)
watch(trackId, () => {
  target.value = sample.value.geometry
  length.value = sample.value.seam_mm
})
const runId = ref('')
const { data: runs, error: listError } = useRecord('replays', () => (playback ? {} : null))
const current = computed(() => runId.value || runs.value?.[0])
const { data: record, error: recordError } = useRecord('simulation', () =>
  current.value ? { id: current.value } : null,
)
const validLength = computed(() => length.value >= 60 && length.value <= 360)
const { data: mapping, error: mapError } = useRecord('scene', () =>
  !playback && validLength.value
    ? {
        id: trackId.value,
        model: studio.model,
        geometry: target.value,
        length: length.value,
      }
    : null,
)
const error = computed(() => listError.value || recordError.value || mapError.value)
const scene = computed(() => (playback ? record.value?.initial : mapping.value))
const states = computed(() => record.value?.events || [])
const result = computed(() => record.value?.result)
const count = computed(() => scene.value?.scene.tip.length || 0)
const duration = computed(() => scene.value?.duration || 0)
const clock = usePlayback(count, duration)
const frame = computed(() => clock.frame.value)
const point = computed(() => states.value[frame.value])
watch(scene, () => {
  clock.stop()
  clock.frame.value = Math.max(0, count.value - 1)
})
function stamp(id) {
  return new Date(Number(id.slice(4)) / 1e6).toLocaleString('zh-CN', { hour12: false })
}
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
  <p v-if="error" class="error">{{ error }}</p>
  <template v-if="!playback">
    <Picker model />
    <div class="controls">
      <label
        >目标几何<select v-model="target">
          <option v-for="(label, k) in studio.overview.geometry" :value="k">{{ label }}</option>
        </select></label
      >
      <label>弧长 / mm<input type="number" min="60" max="360" v-model.lazy.number="length" /></label>
      <span v-if="!validLength" class="error">有效范围 60–360 mm</span>
    </div>
    <section v-if="scene" id="mapping">
      <Pane title="局部参考轨迹" graphic :name="scene.source + '-initial'">
        <Plate :panels="refPanels" :columns="2" />
      </Pane>
      <Pane title="工件坐标系下的参考轨迹" graphic :name="scene.source + '-reference'">
        <template #tools
          ><div class="seg">
            <button
              v-for="(txt, k) in { iso: '三维', top: 'XY', front: 'XZ', side: 'YZ' }"
              :aria-pressed="cam === k"
              @click="cam = k"
            >
              {{ txt }}
            </button>
          </div></template
        >
        <SpatialPlot :traces="traces" :index="frame" :axis="scene.scene.axis" :mode="cam" :key="cam" />
        <Scrubber :clock="clock" :count="count" :duration="duration" />
      </Pane>
      <Pane title="目标轨迹正交投影" graphic :name="scene.source + '-mapping'">
        <Plate :panels="projections(traces)" />
      </Pane>
    </section>
  </template>
  <template v-else>
    <div v-if="runs?.length" class="controls">
      <label
        >历史仿真记录<select :value="current" @change="runId = $event.target.value">
          <option v-for="id in runs" :key="id" :value="id">{{ stamp(id) }}</option>
        </select></label
      >
      <span v-if="scene">{{ studio.overview.geometry[scene.geometry] }} · {{ scene.length }} mm</span>
      <span v-if="scene" class="source">{{ scene.model }} · {{ scene.policy }}</span>
    </div>
    <p v-else-if="runs">当前目录没有三维执行记录。</p>
    <template v-if="scene">
      <section id="execution" class="chapter" v-if="result">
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
            <button class="textbtn" @click="toCsv">CSV</button>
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
          </template>
        </Pane>
        <Pane title="三视图及分轴跟踪误差" graphic :name="result.run + '-views'">
          <Plate :panels="mapped" />
        </Pane>
        <a :href="url('simulation', { id: result.run })">下载原始记录</a>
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
        </details>
      </section>

      <section id="policy" class="chapter" v-if="result">
        <Pane title="残差补偿分量" :name="result.run + '-feedback'" graphic>
          <Plate :panels="corrections" :legend="false" />
          <template #caption
            >{{ methodName ? legend(methodName) : '' }} · 响应系数 {{ scene.response }} · 随机种子
            {{ scene.seed }}</template
          >
        </Pane>
        <details v-if="scene.prior">
          <summary>经验特征的阶段反馈 · {{ scene.prior_ids.length }} 条训练示范</summary>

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
        </details>
      </section>
    </template>
  </template>
</template>
