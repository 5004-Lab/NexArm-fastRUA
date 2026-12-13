<script setup>
import EmpiricalScope from './EmpiricalScope.vue'
import { ref, shallowRef, computed, onUnmounted, watch } from 'vue'
import { request, submit, studio, fmt, downloadJson } from './research.js'
import AgentEvidence from './AgentEvidence.vue'
import ActionResults from './ActionResults.vue'
import { inventory } from './agentStudy.js'
const props = defineProps({ topic: String })
const rebuild = ref(false)
const selected = ref(sessionStorage.getItem('topology-study-id') || ''),
  s = shallowRef(),
  g = shallowRef(),
  p = shallowRef(),
  err = ref(''),
  epoch = ref(0),
  busy = ref(false),
  epochs = ref(8)
const mode = computed(() => ['training', 'results', 'learning', 'generation'].includes(props.topic))
const training = computed(() => props.topic === 'training')
const live = computed(
  () =>
    s.value?.status === 'running' ||
    s.value?.control?.status === 'running' ||
    studio.busy?.job === 'agent_train',
)
let timer,
  controller,
  stopped = false
async function refresh() {
  clearTimeout(timer)
  controller?.abort()
  const ctl = (controller = new AbortController())
  try {
    const get = (params) => request('agent-study', params, null, ctl.signal)
    const next = await get({ id: selected.value })
    if (!next) throw Error('当前无图条件实验记录。')
    if (next.id !== s.value?.id) {
      epoch.value = 0
      p.value = null
    }
    if (next.graph !== s.value?.graph || !g.value) g.value = await get({ id: next.id, part: 'graph' })
    if (ctl.signal.aborted) return
    s.value = next
    const n = epoch.value || next.epoch
    if (
      n &&
      (p.value?.epoch !== n ||
        p.value?.id !== next.id ||
        (next.control?.epoch >= n && !p.value?.rows[0]?.control))
    ) {
      const pred = await get({ id: next.id, part: 'predictions', epoch: n })
      if (ctl.signal.aborted) return
      if (pred.id !== next.id || pred.corpus !== g.value.id || pred.epoch !== n)
        throw Error('实验版本不一致')
      p.value = pred
    }
    err.value = ''
  } catch (e) {
    if (!ctl.signal.aborted) err.value = e.message
  } finally {
    if (!stopped && !ctl.signal.aborted) timer = setTimeout(refresh, live.value ? 1000 : 10000)
  }
}
watch(selected, () => sessionStorage.setItem('topology-study-id', selected.value))
watch([selected, epoch], refresh)
onUnmounted(() => {
  stopped = true
  clearTimeout(timer)
  controller?.abort()
})
async function launch() {
  busy.value = true
  try {
    selected.value = ''
    epoch.value = 0
    await submit({
      job: 'agent_train',
      corpus: g.value.id,
      epochs: epochs.value,
      rebuild: rebuild.value,
    })
    await refresh()
  } catch (ex) {
    err.value = ex.message
  } finally {
    busy.value = false
  }
}
refresh()
</script>
<template>
  <section class="agent-page">
    <p v-if="err" role="alert" class="error">{{ err }}</p>
    <template v-if="s && g && s.corpus === g.id">
      <EmpiricalScope v-if="topic === 'dataset'" :count="g.rows.length" />
      <p v-if="!g.kinetic" class="notation">
        历史语义实验，未注入运动拓扑。<button class="textbtn" @click="selected = ''">
          返回最新实验
        </button>
      </p>
      <div v-if="mode || selected" class="agent-row">
        <label
          >实验记录
          <select v-model="selected" aria-label="训练记录">
            <option value="">最新 · 自动跟随</option>
            <option v-for="id in s.runs" :value="id">{{ id }}</option>
          </select></label
        >
        <span>{{ s.id }} · {{ g.kinetic ? '异构运动拓扑' : '历史语义模型' }}</span>
        <template v-if="training"
          ><label> <input v-model="rebuild" type="checkbox" />重新提炼示范</label
          ><label
            >Epoch
            <input v-model.number="epochs" type="number" min="1" max="50" style="width: 72px" /></label
          ><button class="primary" @click="launch" :disabled="!!studio.busy || live || busy">
            离线训练及无图对照
          </button></template
        >
        <a v-else href="#training">离线训练记录</a
        ><a v-if="topic !== 'learning'" href="#learning">在线生成</a>
        <button class="textbtn" @click="downloadJson(s.id, s)">导出记录</button>
      </div>
      <p v-if="studio.busy?.stage === 'agent_extract'" role="status">
        离线知识提炼 · {{ studio.busy.agent_progress?.processed || 0 }} /
        {{ g.rows.length }} 窗。下方保留上次完成的记录。
      </p>
      <template v-if="['overview', 'dataset', 'perception', 'discovery'].includes(topic)">
        <h3>片段用途和证据覆盖</h3>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>用途</th>
                <th>原片数</th>
                <th>片段数</th>
                <th>局部复看</th>
                <th>语义改判</th>
                <th>有引用</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in inventory(g.rows)">
                <td v-for="item in row">{{ item }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p class="notation">
          {{ new Set(g.rows.map((r) => r.sha256)).size }} 部原片 · {{ g.rows.length }} 个候选窗 ·
          {{ g.nodes.length }} 个分区节点 · {{ g.edges.length }} 条关系。语义改判只表示判断发生变化。
        </p>
      </template>
      <ActionResults
        v-if="mode || topic === 'overview'"
        :topic="topic"
        :g="g"
        :s="s"
        :p="p"
        v-model:epoch="epoch"
      />
      <section v-else aria-label="示范样本实证" class="sample-evidence">
        <AgentEvidence :topic="topic" :g="g" :key="g.id" />
      </section>
    </template>
    <p v-else-if="!err" role="status">读取实验记录…</p>
  </section>
</template>
<style>
.agent-page {
  font-size: 16px;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.agent-page h3 {
  margin: 20px 0 9px;
  font-size: 19px;
}
.agent-page .notation {
  font-size: 15px;
  line-height: 1.65;
}
.agent-row {
  display: flex;
  gap: 10px 16px;
  align-items: center;
  flex-wrap: wrap;
  margin: 12px 0;
}
.agent-row select,
.agent-row button,
.agent-row input {
  min-height: 34px;
  font-size: 15px;
  max-width: 100%;
}
.agent-row label {
  max-width: 100%;
}
.agent-page .pair {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 18px;
}
.agent-page .pair > * {
  min-width: 0;
}
.agent-page table.research-table :is(td, th) {
  font-size: 15px;
  line-height: 1.55;
}
.agent-page .study-scroll {
  margin: 8px 0;
  max-height: 435px;
  overflow: auto;
}
.agent-page thead {
  position: sticky;
  top: 0;
  z-index: 1;
  background: #eef4fa;
}
.agent-page tr.selected td {
  background: #e3f1fb;
}
.agent-page a,
.agent-page .textbtn {
  color: #0068a8;
}
.agent-page details {
  padding: 10px 0;
}
.agent-page summary {
  cursor: pointer;
  font-weight: 600;
  color: var(--navy);
}
@media (max-width: 850px) {
  .agent-page .pair {
    grid-template-columns: 1fr;
  }
}
</style>
