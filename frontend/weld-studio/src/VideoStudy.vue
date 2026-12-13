<script setup>
import { ref, shallowRef, watch, computed, onUnmounted } from 'vue'
import { request, studio, submit, downloadJson, csv, fmt } from './research.js'
import { phase, variants, historyPanels, splits } from './videoStudy.js'
import VideoGraph from './VideoGraph.vue'
import VideoPrediction from './VideoPrediction.vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const props = defineProps({ topic: String })
const training = computed(() => props.topic === 'training')
const graphPage = computed(() =>
  ['discovery', 'detect', 'patterns', 'net', 'encoding', 'overview'].includes(props.topic),
)
const s = shallowRef(null),
  g = shallowRef(null),
  p = shallowRef(null),
  error = ref(''),
  run = ref(''),
  epochs = ref(8),
  pending = ref(false),
  version = ref(''),
  fetching = ref(true)
const live = computed(() => studio.busy?.job === 'video_train')
let timer,
  controller,
  disposed = false
function stop() {
  clearTimeout(timer)
  controller?.abort()
}
onUnmounted(() => {
  disposed = true
  stop()
})
async function refresh() {
  if (disposed) return
  stop()
  const ctl = (controller = new AbortController())
  const get = (page, args) => request(page, args, null, ctl.signal)
  try {
    const selected = run.value
    const next = await get('video-loop', selected ? { id: selected } : {})
    if (ctl.signal.aborted) return
    if (next?.id !== s.value?.id) {
      g.value = null
      p.value = null
    }
    if (
      !next ||
      s.value?.updated !== next.updated ||
      next.status !== s.value?.status ||
      next.replay?.epoch !== s.value?.replay?.epoch ||
      next.runs.length !== s.value?.runs.length
    )
      s.value = next
    if (next?.has_graph && !g.value) g.value = await get('video-loop', { id: next.id, part: 'graph' })
    if (next?.best && next.best.epoch !== p.value?.epoch) {
      p.value = null
      const pred = await get('video-loop', { id: next.id, part: 'predictions' })
      if (pred?.epoch === next.best.epoch) p.value = pred
    }
    if (!version.value) version.value = (await get('dataset', {})).version
    error.value = ''
  } catch (e) {
    if (!ctl.signal.aborted) error.value = e.message
  } finally {
    if (!ctl.signal.aborted) {
      fetching.value = false
      timer = setTimeout(refresh, s.value?.status === 'running' || live.value ? 900 : 6000)
    }
  }
}
watch(
  run,
  () => {
    s.value = g.value = p.value = null
    refresh()
  },
  { immediate: true },
)
watch(live, () => refresh())
const submission = ref('')
async function start() {
  pending.value = true
  submission.value = ''
  try {
    const dataset = await request('dataset')
    version.value = dataset.version
    await submit({ job: 'video_train', epochs: epochs.value, version: version.value })
    run.value = ''
    await refresh()
  } catch (e) {
    submission.value = e.message
  } finally {
    pending.value = false
  }
}
const panels = computed(() => historyPanels(s.value))
const best = computed(() => s.value?.best)
const last = computed(() => s.value?.losses.at(-1))

function exportLog() {
  const v = s.value
  csv(v.id + '-steps', [
    ['step', 'epoch', 'window', 'loss', 'grad_norm', 'val_ade', 'val_fde'],
    ...v.losses.map((a) => {
      const h = v.history.find((r) => r.step === a.step)
      return [a.step, a.epoch, a.sample, a.loss, a.grad, h?.model.ade ?? '', h?.model.fde ?? '']
    }),
  ])
}
</script>
<template>
  <div class="vstudy">
    <div class="bar">
      <label v-if="s"
        >训练记录
        <select v-model="run" aria-label="训练记录">
          <option value="">最新 · 自动跟随</option>
          <option v-for="id in s.runs" :key="id" :value="id">{{ id }}</option>
        </select></label
      >
      <span v-if="s" :title="s.id"
        >{{ s.fusion === 'retrieval' ? '图前缀 + 轨迹检索' : '仅图前缀' }} ·
        {{ new Date(s.started * 1000).toLocaleString('zh-CN', { hour12: false }) }}</span
      >
      <template v-if="training">
        <form @submit.prevent="start" class="bar train-action">
          <label>Epoch <input type="number" min="1" max="50" required v-model.number="epochs" /></label>
          <button
            type="submit"
            :disabled="!version || pending || !!studio.busy || (!run && s?.status === 'running')"
          >
            启动训练
          </button>
        </form></template
      >
      <a v-else href="#training/analysis">训练监控</a>
      <button class="textbtn" v-if="g" @click="downloadJson(s.id + '-graph', g)">导出图谱</button>
    </div>
    <p v-if="submission || error || s?.error" role="alert" class="error">
      {{ submission || error || s?.error }}
    </p>
    <p v-if="!s">{{ fetching ? '加载训练记录…' : '尚无训练记录' }}</p>
    <template v-else>
      <p v-if="version && version !== s.version">当前数据版本已更新，本页沿用训练时的窗口。</p>
      <p v-if="!run && live && studio.busy?.output !== s.id" role="status">正在建立新训练记录…</p>
      <div v-if="training || s.status === 'running' || !g" class="status" role="status">
        <b>{{ phase[s.stage] || s.stage }}</b
        ><span>Epoch {{ s.epoch }} / {{ s.epochs }}</span
        ><span data-step>Step {{ s.step }} / {{ s.steps || '—' }}</span>
        <span v-if="last">Loss {{ fmt(last.loss, 5) }}　{{ last.sample }}</span
        ><span v-if="best">最佳 ADE {{ fmt(best.model.ade, 4) }} L · Epoch {{ best.epoch }}</span>
        <progress :value="s.step" :max="s.steps || 1" aria-label="训练进度" />
      </div>
      <template v-if="g">
        <div class="bar identifiers">
          <span>{{ g.sources.length }} 部原片　{{ g.rows.length }} 个窗口</span
          ><span v-for="(name, key) of splits" :key="key">{{ name }} {{ g.counts[key] || 0 }}</span>
          <span v-if="s.replay"
            >权重复算 {{ s.replay.count }} 窗 · 最大差 {{ s.replay.max_abs_diff }} L</span
          ><code>{{ s.version }}</code>
        </div>
        <VideoGraph v-if="graphPage" :topic="topic" :g="g" :p="p" />
        <template v-if="training && s.losses.length">
          <Pane title="Fast-RUA 优化过程" :name="s.id + '-learning'" graphic>
            <template #tools><button @click="exportLog" class="textbtn">导出 CSV</button></template>
            <Plate :panels="panels" :columns="2" label="训练损失与验证误差" />
            <template #caption>每步训练损失及逐轮验证 ADE · 前 32 点预测后 32 点</template></Pane
          >
          <details v-if="s.history.length">
            <summary>逐轮验证 · {{ s.history.length }} 轮</summary>
            <div class="study-scroll">
              <table class="research-table">
                <thead>
                  <tr>
                    <th>Epoch</th>
                    <th>Step</th>
                    <th>Loss</th>
                    <th v-for="[k, name] of variants" :key="k">{{ name }} ADE / L</th>
                    <th>FDE / L</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="h in s.history" :key="h.epoch">
                    <td>{{ h.epoch }}{{ h.epoch === best?.epoch ? ' *' : '' }}</td>
                    <td>{{ h.step }}</td>
                    <td>{{ fmt(h.loss, 5) }}</td>
                    <td v-for="[k] in variants" :key="k">{{ fmt(h[k].ade, 5) }}</td>
                    <td>{{ fmt(h.model.fde, 5) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </details>
        </template>
        <template
          v-if="best && p && ['overview', 'generation', 'learning', 'training'].includes(topic)"
        >
          <VideoPrediction :p="p" :g="g" :best="best" :id="s.id" :compact="topic === 'overview'" />
        </template>
        <p v-else-if="!graphPage && s.status === 'running'">首轮验证完成后显示轨迹对照。</p>
      </template>
      <details>
        <summary>模型记录及文件摘要</summary>
        <div class="bar">
          <span>{{ s.device }} · LoRA {{ s.lora_parameters }} 参数</span
          ><button class="textbtn" @click="downloadJson(s.id, s)">导出记录</button>
        </div>
        <div class="study-scroll">
          <table class="research-table">
            <tbody>
              <tr v-for="(v, k) in s.gradient" :key="k">
                <th>首步梯度 · {{ k }}</th>
                <td>{{ v.toExponential(5) }}</td>
              </tr>
              <tr
                v-for="(v, k) in {
                  base: s.base_sha256,
                  graph: s.graph_sha256,
                  prior: s.prior_sha256,
                  ...s.weights,
                }"
                :key="k"
              >
                <th>{{ k }}</th>
                <td>
                  <code>{{ v }}</code>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </template>
  </div>
</template>
<style>
.vstudy {
  min-width: 0;
  font-variant-numeric: tabular-nums;
}
.vstudy :is(.bar, .status) {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px 18px;
  margin: 14px 0;
}
.vstudy .train-action {
  margin: 0 0 0 auto;
}
.vstudy .identifiers {
  color: #385268;
  font-size: 15px;
}
.vstudy .identifiers code {
  margin-left: auto;
  font-size: 14px;
}
.vstudy .status {
  padding: 12px 16px;
  background: #f2f7fa;
  color: #17364a;
}
.vstudy progress {
  width: 100%;
  height: 9px;
  accent-color: #0072bd;
}
.vstudy summary {
  cursor: pointer;
  font-weight: 600;
  color: #005c95;
}
.vstudy details {
  margin: 18px 0;
}
.vstudy input[type='number'] {
  width: 74px;
  padding: 6px;
}
.vstudy .study-scroll {
  max-height: 410px;
  overflow: auto;
}
.vstudy video {
  max-width: 100%;
  max-height: 350px;
  background: white;
  display: block;
  margin: auto;
}
.vstudy .pair {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 20px;
  align-items: start;
}
.vstudy .pair > * {
  min-width: 0;
}
.vstudy h3 {
  font-size: 18px;
  margin: 18px 0 8px;
}
.vstudy select {
  max-width: 100%;
}
.vstudy label {
  max-width: 100%;
}
.vstudy .research-table td {
  white-space: nowrap;
}
.vstudy .research-table td.words {
  white-space: normal;
}
@media (max-width: 1050px) {
  .vstudy .pair {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
