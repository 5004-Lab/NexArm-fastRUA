<script setup>
import { computed, watch, ref, shallowRef, onBeforeUnmount } from 'vue'
import { studio, url, request, submit, fmt, splitName, downloadJson } from './research.js'
import { series } from './paper.js'
import StepTrace from './StepTrace.vue'
import Plate from './Plate.vue'
import Pane from './Pane.vue'
import SpatialPlot from './SpatialPlot.vue'

const props = defineProps({ page: String })
const evaluate = props.page === 'pilotResults'
const info = shallowRef(),
  chosen = ref(studio.pilotId || ''),
  phase = ref(''),
  error = ref(''),
  saving = ref(false)
const phases = {
  prepare: '视频图文',
  warmup: '轨迹头预训练',
  tune: 'Fast-RUA 微调',
  predict: '轨迹生成',
  residual: '残差 PPO',
}
studio.pilotId = ''
const run = computed(() => info.value?.status)
const ongoing = computed(() => run.value?.status === 'running')
const current = computed(() => info.value?.current || '')
const labels = { running: '训练中', complete: '已完成', error: '中断', interrupted: '已停止' }
const point = computed(() => info.value?.steps?.at(-1))
const result = computed(() => info.value?.result)
const side = ref(1)
const pair = ref('')
const samples = computed(() => info.value?.predictions?.filter((p) => p.pair === pair.value) || [])
const forecast = computed(() =>
  samples.value.flatMap((row) =>
    ['推进', '横向调整', '法向高度'].map((title, j) => {
      const path = (seq) => seq.map((q, i) => [i / (seq.length - 1), q[j] * row.seam_mm])
      return {
        title: row.side + ' · ' + title,
        xlabel: 'Time / T',
        ylabel: ['Longitudinal / mm', 'Transverse / mm', 'Height / mm'][j],
        lines: [series('仿真示范', path(row.target)), series('模型参考', path(row.reference), 1)],
      }
    }),
  ),
)
const coordinates = computed(() =>
  (result.value?.trials || []).map(({ paths, side }) => ({
    title: side + ' · 工件坐标系',
    xlabel: 'Time / T',
    ylabel: '3D distance / mm',
    lines: ['baseline', 'corrected'].map((name, i) =>
      series(
        methods[name],
        paths[name].map((p, j) => [
          j / (paths.target.length - 1),
          Math.hypot(...p.map((v, k) => v - paths.target[j][k])),
        ]),
        i ? 2 : 0,
      ),
    ),
  })),
)
let sequence = 0,
  timer
function stamp(id) {
  return new Date(Number(id.slice(4)) / 1e6).toLocaleString('zh-CN', { hour12: false })
}
async function refresh() {
  const ticket = ++sequence
  clearTimeout(timer)
  try {
    const x = await request('pilot', chosen.value ? { id: chosen.value } : {})
    if (ticket !== sequence) return
    if (x.current !== current.value) {
      phase.value = ''
      pair.value = ''
    }
    if (!pair.value && x.meta) pair.value = x.meta.pairs[0]?.pair || ''
    info.value = x
    error.value = ''
  } catch (e) {
    if (ticket === sequence) error.value = e.message
  } finally {
    if (ticket === sequence && (ongoing.value || studio.busy?.job === 'pilot'))
      timer = setTimeout(refresh, 1000)
  }
}
watch([chosen, () => studio.busy?.job === 'pilot'], refresh, { immediate: true })
onBeforeUnmount(() => {
  sequence++
  clearTimeout(timer)
})
async function start() {
  if (saving.value || studio.busy) return
  saving.value = true
  try {
    await submit({ job: 'pilot' })
    chosen.value = ''
    phase.value = ''
    await refresh()
  } catch (e) {
    error.value = e.message
  } finally {
    saving.value = false
  }
}
const table = computed(() => {
  const d = info.value,
    s = run.value
  if (!s) return []
  const activeIndex = Object.keys(phases).indexOf(s.phase)
  return Object.entries(phases).map(([k, label], i) => {
    let total = d.budget[k]
    let done = d.logs[k]?.length ?? 0
    if (k === 'prepare') done = d.meta ? d.meta.videos.length : s.phase === k ? s.done : 0
    if (k === 'predict') done = d.predictions?.length ?? d.result?.predictions ?? 0
    const status = activeIndex === i ? s.status : i < activeIndex ? 'complete' : ''
    const unit = k === 'predict' ? '条' : k === 'prepare' ? '段' : k === 'residual' ? '次' : '轮'
    if (k === 'tune' && point.value) {
      total = point.value.total
      done = point.value.step
    }
    return { k, label, total, done, status, unit: k === 'tune' && point.value ? '步' : unit }
  })
})
const visible = computed(() => phase.value || (result.value ? 'tune' : run.value?.phase))
const chart = computed(() => {
  const k = visible.value
  if (!info.value?.logs?.[k]?.length) return []
  const hist = info.value.logs[k]
  const ppo = k === 'residual'
  const names = ppo
    ? [
        ['reward', '累计回报', 'Return'],
        ['ade', '参考跟踪误差', 'ADE / L'],
        ['feature_mae', '动作特征偏差', 'Feature MAE'],
        ['prior_mae', '训练先验偏差', 'Prior MAE'],
      ]
    : [
        ['trajectory', '轨迹损失', 'Trajectory loss'],
        ['experience', '经验差分损失', 'Contrast loss'],
        ['ade', '验证集平面偏差', 'ADE / L'],
        ['feature_mae', '验证集特征误差', 'Feature MAE'],
        ['caption', '图文损失', 'Caption NLL'],
        ['language', '工具调用损失', 'Tool loss'],
      ]
  return names
    .filter(([key]) => k !== 'warmup' || !['caption', 'language'].includes(key))
    .map(([key, title, ylabel]) => {
      const curve = (val, fn) =>
        series(
          val ? '验证集' : '训练集',
          hist.map((r) => [r.iteration ?? r.epoch, fn(r)]),
          val ? 1 : 0,
          { dots: hist.length < 10 },
        )
      const val = ['ade', 'feature_mae'].includes(key)
      const lines = ppo
        ? [curve(false, (r) => r.train[key]), curve(true, (r) => r.validation[key])]
        : key === 'caption'
          ? [curve(false, (r) => r.caption), curve(true, (r) => r.caption_val)]
          : [curve(val, (r) => (val ? r.validation[key] : r[key]))]
      if (key === 'caption' && Number.isFinite(info.value.model?.initial_caption_nll)) {
        lines[1].data.unshift([0, info.value.model.initial_caption_nll])
      }
      return {
        title,
        xlabel: ppo ? 'Update' : 'Epoch',
        ylabel,
        integer: true,
        lines,
        marks:
          result.value && k !== 'warmup' ? [ppo ? result.value.policy_step : result.value.selected] : [],
      }
    })
})
const methods = {
  standalone: '独立轨迹头',
  reference: 'Fast-RUA 参考',
  baseline: '无补偿',
  corrected: '残差补偿',
}
const traces = computed(() => {
  const p = result.value.trials[side.value].paths
  return [
    series('仿真示范', p.target, 0),
    series('模型参考', p.reference, 1),
    series('残差补偿', p.corrected, 2),
  ]
})
const elapsed = computed(() =>
  Math.max(0, Math.floor((run.value?.end ?? info.value?.now) - run.value?.start)),
)
</script>
<template>
  <h1>{{ evaluate ? '小样本仿真评估' : '小样本训练' }}</h1>
  <div class="controls">
    <label v-if="info?.runs.length"
      >运行记录<select v-model="chosen" aria-label="训练记录">
        <option value="">最新一轮</option>
        <option v-for="id in info.runs" :value="id" :key="id">{{ stamp(id) }}</option>
      </select></label
    >
    <button
      v-if="!evaluate && studio.overview.can_generate"
      class="primary"
      :disabled="!!studio.busy || saving || ongoing"
      @click="start"
    >
      启动小样本训练
    </button>
    <button v-if="run" class="textbtn" @click="downloadJson(current, info)">日志 ↓</button>
    <span class="source" v-if="run" role="status"
      >{{ labels[run.status] }} · {{ stamp(current) }}
      <template v-if="ongoing || run.end"> · {{ elapsed }} s</template></span
    >
  </div>
  <p v-if="error || run?.error" class="error">{{ error || run.error }}</p>
  <p v-if="!info && !error" role="status">读取训练记录…</p>
  <template v-if="run && !evaluate">
    <div class="flow" v-if="info.meta">
      <div>
        <b>输入</b> {{ info.meta.videos.length }} 段视频图文 ·
        {{ info.meta.pairs.length }} 对圆弧仿真示范
      </div>
      <div v-if="result">
        <b>输出</b> {{ result.predictions }} 条参考轨迹 · {{ result.trials.length }} 条留出仿真轨迹
      </div>
    </div>
    <ol class="pipeline" aria-label="训练步骤">
      <li v-for="p in table" :key="p.k">
        <button
          :disabled="!p.status"
          :aria-pressed="visible === p.k"
          @click="phase = phase === p.k ? '' : p.k"
        >
          <strong>{{ p.label }}</strong
          ><progress :aria-label="p.label" :value="p.done" :max="p.total"></progress>
          <span v-if="p.status">{{ p.done }} / {{ p.total }} {{ p.unit }}</span>
          <span v-else>—</span>
        </button>
      </li>
    </ol>
    <div v-if="ongoing" class="split progressline" role="status">
      <b>{{ phases[run.phase] }} · 实时追踪</b>
      <span v-if="run.phase === 'tune' && point"
        >第 {{ point.epoch }} 轮　轨迹损失 {{ fmt(point.trajectory, 6) }}　{{ point.last_pair }}</span
      >
      <span v-if="run.phase === 'residual' && info.logs.residual.length"
        >验证回报 {{ fmt(info.logs.residual.at(-1).validation.reward, 3) }}</span
      >
      <button v-if="phase" @click="phase = ''" class="textbtn">跟随当前步骤</button>
    </div>
    <div v-if="visible === 'prepare' && info.captions?.length" class="frames">
      <figure v-for="v in info.captions" :key="v.id">
        <a href="#experience" @click="studio.clip = v.id">
          <img :src="url('pilot-image', { run: current, id: v.id })" :alt="v.caption" />
          {{ splitName[v.split] }} · {{ v.revisions?.length ? '人工讲解' : '弱标注' }}　查看视频 ↗
        </a>
        <figcaption>{{ v.caption }}</figcaption>
      </figure>
    </div>
    <Pane
      v-if="visible === 'predict' && forecast.length"
      :name="current + '-' + pair"
      title="局部连续参考轨迹"
      graphic
    >
      <template #tools>
        <select v-model="pair" aria-label="仿真示范配对">
          <option v-for="p in info.meta.pairs" :key="p.pair" :value="p.pair">
            {{ p.operator }} · {{ splitName[p.split] }}
          </option>
        </select>
        <span v-for="s in samples" :key="s.side">{{ s.side }}　{{ fmt(s.duration) }} s</span>
      </template>
      <Plate :panels="forecast" />
    </Pane>
    <template v-if="visible === 'tune' && info.steps.length">
      <div v-if="info.model" class="source modelinfo">
        <span
          >{{ info.model.backend }} · LoRA r = {{ info.model.lora_rank
          }}{{ info.model.nf4 ? ' · NF4' : '' }}</span
        >
        <span>可训练参数 {{ info.model.trainable.toLocaleString() }}</span>
        <span>动作头学习率 {{ info.model.action_lr.toExponential() }}</span>
      </div>
      <StepTrace :steps="info.steps" :name="current" />
    </template>
    <Pane
      v-if="chart.length"
      :name="current + '-' + visible"
      :title="phases[visible] + ' · ' + (visible === 'residual' ? '逐次更新' : '逐轮指标')"
      graphic
    >
      <Plate :panels="chart" :columns="chart.length === 4 ? 2 : 3" />
    </Pane>
    <div class="next" v-if="result">
      <a href="#pilotResults" @click="studio.pilotId = current">留出仿真评估 →</a>
    </div>
    <section v-if="info.meta" class="chapter">
      <h2>训练输入</h2>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>信号</th>
              <th>训练</th>
              <th>验证</th>
              <th>留出</th>
              <th>用途</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="[key, label, goal] in [
                ['videos', '视频图文', '画面描述'],
                ['pairs', '仿真配对', '连续轨迹'],
              ]"
            >
              <td>{{ label }}</td>
              <td v-for="split in ['train', 'val', 'test']">
                {{ info.meta[key].filter((v) => v.split === split).length }}
              </td>
              <td>{{ goal }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>
  </template>
  <template v-if="evaluate && result">
    <div class="flow">
      <div><b>留出</b> {{ result.trials.length }} 条圆弧仿真轨迹</div>
      <div>
        <b>验证集选择</b> 微调第 {{ result.selected }} 轮 · PPO 第 {{ result.policy_step }} 次更新
      </div>
    </div>
    <Pane :name="current + '-' + side" title="工件坐标系中的三维轨迹" graphic>
      <template #tools
        ><select aria-label="留出仿真轨迹" v-model.number="side">
          <option v-for="(t, i) in result.trials" :value="i" :key="t.id">{{ t.id }}</option>
        </select></template
      >
      <SpatialPlot :traces="traces" :index="80" :key="current + side" />
    </Pane>
    <Pane :name="current + '-distance'" title="逐点三维位置偏差" graphic>
      <Plate :panels="coordinates" :columns="2" />
    </Pane>
    <h2>留出轨迹的局部误差</h2>
    <div class="tablebox">
      <table>
        <thead>
          <tr>
            <th>方法</th>
            <th>局部 ADE / mm</th>
            <th>P95 / mm</th>
            <th>特征偏差</th>
            <th>配对差分偏差</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(name, k) in methods" :key="k">
            <td>{{ name }}</td>
            <td v-for="f in ['local_ade_mm', 'local_p95_mm', 'feature_mae', 'pair_mae']" :key="f">
              {{ fmt(result.metrics[k][f], 5) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </template>
  <a v-if="evaluate" href="#pilot" @click="studio.pilotId = current">小样本训练记录 →</a>
</template>
<style scoped>
.pipeline {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 12px;
  list-style: none;
  margin: 22px 0;
  padding: 0;
}
.pipeline button {
  width: 100%;
  text-align: left;
  border: 0;
  background: none;
  padding: 8px 0;
}
.pipeline progress {
  display: block;
  width: 100%;
  height: 6px;
  margin: 12px 0;
  accent-color: #087777;
  border: 0;
}
.pipeline progress::-webkit-progress-bar {
  background: #e4ecf2;
}
.pipeline progress::-webkit-progress-value {
  background: #087777;
}
.pipeline [aria-pressed='true'] strong {
  color: #0072bd;
}
.pipeline [aria-pressed='true'] progress::-webkit-progress-value {
  background: #0072bd;
}
.pipeline span {
  color: #405970;
  font-variant-numeric: tabular-nums;
}
.flow {
  display: flex;
  gap: 8px 23px;
  flex-wrap: wrap;
  margin-top: 18px;
  padding: 12px 0;
  border-block: 1px solid var(--line);
  justify-content: space-between;
}
.flow b {
  margin-right: 8px;
  color: #007572;
}
.modelinfo {
  display: flex;
  gap: 8px 24px;
  flex-wrap: wrap;
}
.frames {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 400px), 1fr));
  gap: 24px;
}
.frames figure {
  margin: 0;
}
.frames img {
  width: 100%;
  display: block;
  margin-bottom: 8px;
}
.frames figcaption {
  margin-top: 4px;
  line-height: 1.55;
}
.pipeline li {
  min-width: 0;
}
.pipeline button:not(:disabled):hover strong {
  color: #0072bd;
}
.progressline {
  font-size: 16px;
  margin: 0 0 12px;
}
@media (max-width: 850px) {
  .pipeline {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
