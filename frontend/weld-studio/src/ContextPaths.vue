<script setup>
import { computed, ref, watch } from 'vue'
import { arms, modes, panels, trackMeasures } from './contextStudy.js'
import { directPanels } from './contextStudy.js'
import { fmt, url, downloadJson } from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import Trajectory3D from './Trajectory3D.vue'
const props = defineProps({ data: Object, index: Number, legacy: Boolean })
const h = defineModel('h', { type: Number, default: 1 })
const branch = ref('trend'),
  compare = ref('hold'),
  step = ref(0),
  movie = ref()
const r = computed(() => props.data.references[props.index])
const full = computed(() => directPanels(r.value, props.data.examples[32], props.index))
const reference = computed(() => (props.legacy ? '光流参照' : '原始跟踪'))
const method = computed(() => (h.value === 32 ? branch.value : 'real'))
const methods = computed(() => props.data.examples[h.value])
const choices = computed(() => Object.keys(methods.value).filter((k) => k !== method.value))
watch([h, method], () => {
  compare.value =
    h.value === 32
      ? method.value === 'detail'
        ? 'real'
        : method.value === 'multiscale'
          ? 'trend'
          : method.value === 'trend' && !props.legacy
            ? 'crossed'
            : props.legacy
              ? 'previous'
              : 'hold'
      : 'hold'
  step.value = 0
})
watch(r, () => {
  step.value = 0
})
const track = (k) => methods.value[k][props.index]
const pred = computed(() => track(method.value))
const other = computed(() => track(compare.value))
const charts = computed(() =>
  panels(
    r.value,
    pred.value,
    other.value,
    arms[compare.value],
    reference.value,
    arms[method.value],
  ),
)
const summary = computed(() =>
  [method.value, compare.value].map((k) => ({
    name: arms[k],
    ...trackMeasures(r.value, track(k)),
  })),
)
const cut = computed(() => Math.floor(step.value / h.value) * h.value)
const match = computed(() => r.value.matches[cut.value])
const marker = computed(() => [
  r.value.xy[32 + step.value],
  pred.value[step.value],
  other.value[step.value],
])
watch(step, seek)
function seek() {
  if (movie.value) movie.value.currentTime = r.value.times[step.value + 32]
}
function save() {
  downloadJson(r.value.code + '-H' + h.value, {
    reference: r.value,
    horizon: h.value,
    seed: 42,
    predictions: Object.fromEntries(Object.keys(methods.value).map((k) => [k, track(k)])),
  })
}
</script>
<template>
  <section class="context-paths">
    <Pane title="整段预测的空间形态" :name="r.code + '-direct'" graphic>
      <Plate :panels="full" :columns="3" />
      <template #caption
        >相同坐标范围下的 32 点预测，仅使用前段观测。三幅图均以第 32
        点为原点，标出行程比。摆动范围接近仍可能出现提前换向或相位滞后。</template
      >
    </Pane>
    <div class="agent-row">
      <label
        >预测方式
        <select v-model.number="h" aria-label="预测方式">
          <option v-for="k in [1, 4, 32]" :key="k" :value="k">{{ modes[k] }}</option>
        </select></label
      >
      <label v-if="h === 32"
        >整段模型
        <select v-model="branch" aria-label="整段模型">
          <option v-for="k in ['real', 'detail', 'trend', 'multiscale']" :key="k" :value="k">
            {{ arms[k] }}
          </option>
        </select></label
      >
      <label
        >对照
        <select v-model="compare" aria-label="轨迹对照">
          <option v-for="k in choices" :value="k" :key="k">{{ arms[k] }}</option>
        </select></label
      >
      <button class="textbtn" @click="save">导出本窗坐标</button>
    </div>
    <p>
      <strong>{{ r.code }} · {{ modes[h] }}</strong
      >　{{
        h === 32
          ? '第 32 点后不再读取观测。'
          : '每次只用此前已观测位置预测接下来的 ' +
            h +
            ' 点。整条曲线由 ' +
            32 / h +
            ' 次预测拼接。'
      }}{{
        ['detail', 'multiscale'].includes(method)
          ? '叠加训练示范中去除趋势的局部变化，系数由验证集选定。'
          : ''
      }}
    </p>
    <Pane
      :title="'轨迹对照 · ' + arms[method]"
      :name="r.code + '-' + method + '-' + compare + '-h' + h"
      graphic
    >
      <Plate :panels="charts" :columns="2" />
      <template #caption
        >黑线为{{
          reference
        }}，蓝色虚线为预测。圆点为首个预测的起点。坐标按原画面宽高归一化，未作时间配准。单窗固定种子
        42。</template
      >
    </Pane>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>当前窗口</th>
            <th>ADE ↓</th>
            <th>末点误差 ↓</th>
            <th>离散 Fréchet ↓</th>
            <th>行程比 ≈ 1</th>
            <th>最大偏移比 ≈ 1</th>
            <th>最大误差时刻 / s</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in summary" :key="m.name">
            <th>{{ m.name }}</th>
            <td>{{ fmt(m.ade, 5) }}</td>
            <td>{{ fmt(m.fde, 5) }}</td>
            <td>{{ fmt(m.frechet, 5) }}</td>
            <td>{{ fmt(m.length, 3) }}</td>
            <td>{{ fmt(m.reach, 3) }}</td>
            <td>{{ fmt(r.times[32 + m.e.indexOf(Math.max(...m.e))]) }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div class="evidence" :class="{ withFrame: legacy }">
      <div class="audit" v-if="legacy" :style="{ '--ratio': r.width / r.height }">
        <video
          playsinline
          muted
          preload="metadata"
          ref="movie"
          :key="r.video + r.code"
          :src="url('video', { id: r.video })"
          @loadedmetadata="seek"
        />
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="原帧上的参照点和预测点">
          <line
            :x1="marker[0][0]"
            :y1="marker[0][1]"
            :x2="marker[1][0]"
            :y2="marker[1][1]"
            stroke="white"
            stroke-width="1.5"
            vector-effect="non-scaling-stroke"
          />
          <ellipse
            v-for="(p, i) of marker"
            :key="i"
            :cx="p[0]"
            :cy="p[1]"
            :rx="(9 - i * 2) / r.width"
            :ry="(9 - i * 2) / r.height"
            :stroke="['#70ff80', '#53bfff', '#ff9a54'][i]"
            stroke-width="2"
            vector-effect="non-scaling-stroke"
            fill="none"
          />
        </svg>
      </div>
      <div>
        <h3>第 {{ step + 1 }} 个预测点　{{ fmt(r.times[32 + step]) }} s</h3>
        <input type="range" min="0" max="31" v-model.number="step" aria-label="逐点核对" />
        <div class="agent-row">
          <button class="textbtn" @click="step = summary[0].e.indexOf(Math.max(...summary[0].e))">
            定位最大偏差
          </button>
          <span v-if="legacy">绿圈为光流，蓝圈为预测，橙圈为对照</span>
        </div>
        <p>
          该点偏差 {{ fmt(summary[0].e[step], 5) }}，对照
          {{ fmt(summary[1].e[step], 5) }}。本次预测使用截至 {{ fmt(r.actual[31 + cut], 3) }} s
          的观测。
        </p>
        <p v-if="['trend', 'multiscale'].includes(method)">
          推进方向取自前 32 点。长时匹配权重最高的示范为 {{ r.trend[0] }}，占
          {{ fmt(r.trend[1] * 100, 1) }}%。{{
            method === 'multiscale' ? '局部变化来自 ' + match.code + '。' : ''
          }}
        </p>
        <template v-else>
          <p>
            首步权重最高的示范为 {{ match.code }}（{{ fmt(match.time) }} s），占候选权重的
            {{ fmt(match.weight * 100, 1) }}%。模型首步经验权重
            {{ fmt(match.gate[0] * 100, 1) }}%，本段位移校正系数 {{ fmt(match.gain, 3) }}。
          </p>
          <details>
            <summary>候选排序依据</summary>
            <p>
              运动距离 {{ fmt(match.distance[1], 3) }}，阶段距离
              {{ fmt(match.distance[2], 3) }}，画面距离 {{ fmt(match.distance[3], 3) }}。网络对 24
              段候选重新分配权重。首步、2–4、5–12、13–32 步的经验权重依次为
              {{ match.gate.map((v) => fmt(v * 100, 1) + '%').join('、') }}。
            </p>
          </details></template
        >
      </div>
    </div>
    <Pane title="时空轨迹" :name="r.code + '-space-' + method + '-' + h" graphic>
      <Trajectory3D
        :code="r.code"
        :times="r.times"
        :observed="r.xy.slice(0, 32)"
        :target="r.xy.slice(32)"
        :pred="pred"
        :control="other"
        :model-name="arms[method]"
        :control-name="arms[compare]"
        :reference-name="reference"
      />
      <template #caption
        >第三轴为时间，横纵轴为归一化图像坐标。{{
          !legacy && r.stabilized ? '当前窗口已扣除估计的镜头位移。' : ''
        }}</template
      >
    </Pane>
  </section>
</template>
<style scoped>
.evidence {
  display: grid;
  align-items: center;
  gap: 24px;
  margin: 1.25rem 0;
}
.withFrame {
  grid-template-columns: minmax(200px, 38%) 1fr;
}
.audit {
  position: relative;
  justify-self: center;
  width: min(100%, calc(350px * var(--ratio)));
  aspect-ratio: var(--ratio);
  height: auto;
  overflow: hidden;
}
.audit video,
.audit svg {
  position: absolute;
  inset: 0;
  display: block;
  width: 100%;
  height: 100%;
}
.audit svg {
  position: absolute;
  inset: 0;
  pointer-events: none;
}
.evidence input[type='range'] {
  width: 100%;
  accent-color: #0072bd;
}
.evidence h3 {
  margin: 0 0 8px;
}
.evidence p {
  margin: 0.6em 0;
}
.context-paths :deep(.agent-row) {
  flex-wrap: wrap;
}
@media (max-width: 780px) {
  .withFrame {
    grid-template-columns: 1fr;
  }
}
</style>
