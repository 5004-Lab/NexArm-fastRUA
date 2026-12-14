<script setup>
import { computed, ref, shallowRef, watch } from 'vue'
import { request, csv, fmt } from './research.js'
import { fetchHead } from './direction.js'
import { curves, inventory } from './agentStudy.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'

const props = defineProps({ s: Object, g: Object })
const emit = defineEmits(['select'])
const archive = shallowRef(new Map()),
  errors = ref([]),
  field = ref('ade')
// Keep the active run in the same cache as the other versions when a different row is selected.
watch(
  () => props.s,
  (run) => {
    archive.value = new Map(archive.value).set(run.id, run)
  },
  { immediate: true },
)
const ids = computed(() => [...new Set([...(props.s.runs || []), props.s.id])])
const runs = computed(() =>
  ids.value.map((id) => (id === props.s.id ? props.s : archive.value.get(id))).filter(Boolean),
)
const rowCount = computed(() => runs.value.reduce((n, r) => n + r.history.length, 0))
const rounds = computed(() =>
  [...new Set(runs.value.flatMap((r) => r.history.map((h) => h.epoch)))].sort((a, b) => a - b),
)
const fields = {
  ade: '图条件 ADE',
  fde: '图条件 FDE',
  loss: '训练损失',
  semantic: '屏蔽运动编码 ADE',
  without: '屏蔽图输入 ADE',
  control: '独立无图 ADE',
  still: '末点保持 ADE',
}
const lookup = (r, h, k) => {
  if (!h) return null
  if (k === 'loss') return h.loss
  if (k === 'control') return r.control?.history.find((t) => t.epoch === h.epoch)?.model?.ade
  if (k === 'ade' || k === 'fde') return h.model?.[k]
  return h[k]?.ade
}
const matrix = computed(() =>
  runs.value.map((r) => {
    const cells = rounds.value.map((e) =>
      lookup(
        r,
        r.history.find((h) => h.epoch === e),
        field.value,
      ),
    )
    const valid = cells.filter(Number.isFinite)
    return { r, cells, min: Math.min(...valid), max: Math.max(...valid) }
  }),
)
function shade(x, row) {
  if (!Number.isFinite(x)) return {}
  const q = (x - row.min) / (row.max - row.min || 1)
  return {
    backgroundColor:
      'rgb(' + [244 - 218 * q, 249 - 154 * q, 253 - 100 * q].map(Math.round).join(',') + ')',
    color: q > 0.56 ? 'white' : '#122d44',
  }
}
function exportAll() {
  csv('Weld-RUA-experiments', [
    [
      'id',
      'corpus',
      'graph',
      'train',
      'validation',
      'seed',
      'epoch',
      'step',
      'loss',
      'ade',
      'fde',
      'maskedMotionADE',
      'maskedMotionFDE',
      'noGraphADE',
      'noGraphFDE',
      'retrainedADE',
      'retrainedFDE',
      'staticADE',
      'staticFDE',
    ],
    ...runs.value.flatMap((r) =>
      r.history.map((h) => {
        const other = r.control?.history.find((c) => c.epoch === h.epoch)
        return [
          r.id,
          r.corpus,
          r.graph,
          r.train,
          r.validation,
          r.seed,
          h.epoch,
          h.step,
          h.loss,
          ...[h.model, h.semantic, h.without, other?.model, h.still].flatMap((x) => [
            x?.ade ?? '',
            x?.fde ?? '',
          ]),
        ]
      }),
    ),
  ])
}
watch(
  () => ids.value.join(','),
  async (_, old, clean) => {
    const controller = new AbortController()
    clean(() => controller.abort())
    errors.value = []
    const query = async (id) => {
      if (id === props.s.id || archive.value.has(id)) return
      try {
        const state = await request('agent-study', { id }, null, controller.signal)
        if (state?.id !== id || !Array.isArray(state.history)) throw new Error('训练记录编号不符')
        if (!controller.signal.aborted) archive.value = new Map(archive.value).set(id, state)
      } catch (e) {
        if (!controller.signal.aborted) errors.value.push(id + '　' + e.message)
      }
    }
    for (let i = 0; i < ids.value.length && !controller.signal.aborted; i += 3)
      await Promise.all(ids.value.slice(i, i + 3).map(query))
  },
  { immediate: true },
)
const timing = computed(() =>
  runs.value.flatMap((r) =>
    (r.timings || []).map((t) => [
      r.id,
      t.code,
      t.cold ? '冷启动' : '已加载',
      t.paths,
      fmt(t.policy_ms, 2),
      fmt(t.total_ms, 2),
    ]),
  ),
)
const summaries = shallowRef({})
watch(
  runs,
  async (list) => {
    for (const run of list) {
      if (summaries.value[run.id] || run.status !== 'complete') continue
      try {
        const h = await fetchHead(run)
        if (h) summaries.value = { ...summaries.value, [run.id]: h.summary }
      } catch (e) {
        errors.value = [...new Set([...errors.value, run.id + ' ' + e.message])]
      }
    }
  },
  { immediate: true },
)
const available = computed(() =>
  runs.value.map((r) => ({ r, d: summaries.value[r.id] })).filter((t) => t.d),
)
const better = (a, b, k) => available.value.filter(({ d }) => d[a][k] < d[b][k]).length
const counts = computed(() => inventory(props.g.rows))
</script>
<template>
  <section class="prose experiment-index">
    <h2>实验总览</h2>
    <p><a href="#results/audit">6.11　操作轨迹的跨方法评估</a>　卡尔曼滤波、DLinear、PatchTST、Chronos-2，<a href="#results/audit/legacy">光流往返复核</a>。</p>
    <p><a href="#results/intent">6.10　操作意图引导的空间推进预测</a>　比较整段预测和四点更新，逐段核对推进、换向、停留。<a href="#results/intent/legacy">光流复核</a></p>
    <p><a href="#results/context">6.9　情境驱动的经验选择</a>　核对原帧上的偏差，比较整段预测、每四点更新和逐点更新。</p>
    <p><a href="#results/stage">6.8　动作阶段预测实验</a>　检验推进、换向和停留能否改善局部调速。逐窗对比停留时长、发生时刻及运动误差。</p>
    <p><a href="#results/phase">6.7　相位对齐实验</a>　真实图谱、打乱图谱、无图谱及关闭相位旋转的独立重训。对照原始检索，分析摆幅偏差、换向频率和位置误差。</p>
    <p><a href="#results/corpus">6.6　教学视频独立评估</a>　按教学原片隔离训练、验证和测试。查看窗口筛选、训练图谱、跨原片打乱对照和输入消融。</p>
    <p><a href="#results/retrieval">6.5　经验检索实验</a>　真实图谱、打乱图谱、无图谱各自训练。两轮共 30 次训练单独报告，按原片或窗口汇总。</p>
    <p>
      以下先导实验以原片为单位划分训练集和验证集。每个窗口取 64 个轨迹点，模型根据前 32 点及观测图像生成后 32
      点。参照轨迹来自光流估计。以下按实验版本分别报告
      {{ runs.length }} 组记录的 {{ rowCount }} 个训练轮次。
    </p>
    <template v-if="available.length">
      <div class="study-scroll">
        <table class="research-table archive">
          <caption>
            末轮对照　同组、同窗评价，选择编号查看该版本
          </caption>
          <thead>
            <tr>
              <th>实验编号</th>
              <th>原始 ADE</th>
              <th>无图重训 ADE</th>
              <th>末点保持 ADE</th>
              <th>校正 ADE</th>
              <th>校正无图 ADE</th>
              <th>原始 FDE</th>
              <th>校正 FDE</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="{ r, d } in available" :key="r.id" :class="{ highlight: r.id === s.id }">
              <th>
                <button class="textbtn" @click="emit('select', r.id)">
                  {{ r.id }}
                </button>
              </th>
              <td v-for="k in ['base', 'control', 'hold', 'selected', 'noGraph']" :key="k">
                {{ fmt(d[k].ade, 6) }}
              </td>
              <td>{{ fmt(d.base.fde, 6) }}</td>
              <td>{{ fmt(d.selected.fde, 6) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        在 {{ available.length }} 组历史记录中，原始图条件策略的 ADE 有
        {{ better('base', 'control', 'ade') }} 组低于无图重训、{{
          better('base', 'hold', 'ade')
        }}
        组低于末点保持。方向校正后，{{ better('selected', 'base', 'ade') }} 组 ADE 降低，{{
          better('selected', 'base', 'fde')
        }}
        组 FDE 降低。部分版本共用原片和图谱，这些计数仅描述历史表现，不能作为独立重复试验。<a
          href="#results/direction"
          >查看校正消融</a
        >
      </p>
    </template>
    <p v-if="errors.length" role="alert">{{ errors.join('、') }}</p>
    <div class="agent-row">
      <label
        >逐轮指标
        <select v-model="field" aria-label="全实验逐轮指标">
          <option v-for="(v, k) in fields" :value="k">{{ v }}</option>
        </select></label
      >
      <button class="textbtn" :disabled="runs.length !== ids.length" @click="exportAll">
        导出全部轮次 CSV
      </button>
    </div>
    <div class="study-scroll">
      <table class="research-table archive">
        <caption>
          各组训练记录　{{
            fields[field]
          }}
        </caption>
        <thead>
          <tr>
            <th>实验编号</th>
            <th>训练 / 验证</th>
            <th v-for="n in rounds" :key="n">第 {{ n }} 轮</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in matrix" :key="row.r.id">
            <th>
              <button
                :aria-pressed="s.id === row.r.id"
                class="textbtn"
                @click="emit('select', row.r.id)"
              >
                {{ row.r.id }}
              </button>
            </th>
            <td>{{ row.r.train }} / {{ row.r.validation }}</td>
            <td v-for="(v, i) in row.cells" :key="i" :style="shade(v, row)">
              {{ fmt(v, field === 'loss' ? 6 : 5) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="notation">
      各行独立着色，颜色越深表示该组内的数值越高。横线表示该设置没有记录。不同版本可能采用不同样本，表中不进行跨版本排名。选择实验编号可查看对应样本和模型。
    </p>
    <h3>当前实验的示范分布</h3>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>用途</th>
            <th>原片数</th>
            <th>窗口数</th>
            <th>局部复看</th>
            <th>类别修订</th>
            <th>讲解引用</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="x in counts" :key="x[0]">
            <td v-for="(v, i) in x" :key="i">{{ v }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      {{ s.id }} 的图谱包含 {{ g.nodes.length }} 个节点和
      {{ g.edges.length }}
      条关系。模型只读取训练分区的经验路径。复看和类别修订按窗口计数，不能直接解释为准确率。
    </p>
    <Pane v-if="s.history.length" title="策略学习曲线" :name="s.id + '-study'" graphic>
      <Plate :panels="curves(s)" :columns="3" />
      <template #caption>左图按优化步展示训练损失，后两图按轮次展示各策略的验证误差。</template>
    </Pane>
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          各轮验证误差　按窗口等权平均
        </caption>
        <thead>
          <tr>
            <th>轮次</th>
            <th>优化步</th>
            <th>损失</th>
            <th>图条件 ADE</th>
            <th>图条件 FDE</th>
            <th>屏蔽运动 ADE</th>
            <th>去图 ADE</th>
            <th>无图重训 ADE</th>
            <th>末点保持 ADE</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="h in s.history" :key="h.epoch">
            <th>{{ h.epoch }}</th>
            <td>{{ h.step }}</td>
            <td>{{ fmt(h.loss, 6) }}</td>
            <td v-for="k in ['ade', 'fde', 'semantic', 'without', 'control', 'still']" :key="k">
              {{ fmt(lookup(s, h, k), 5) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <details v-if="timing.length">
      <summary>在线推理耗时 · {{ timing.length }} 次观测</summary>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>实验编号</th>
              <th>片段</th>
              <th>模型状态</th>
              <th>经验路径数</th>
              <th>策略 / ms</th>
              <th>总耗时 / ms</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, j) in timing" :key="j">
              <td v-for="(v, i) in row" :key="i">{{ v }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </section>
</template>
<style scoped>
.experiment-index .archive :is(td, th) {
  white-space: nowrap;
  text-align: center;
  padding: 9px 7px;
}
.archive button[aria-pressed='true'] {
  font-weight: bold;
  text-decoration: underline;
  text-underline-offset: 4px;
}
.experiment-index .notation {
  text-indent: 0;
}
</style>
