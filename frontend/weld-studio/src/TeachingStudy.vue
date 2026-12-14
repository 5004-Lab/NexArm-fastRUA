<script setup>
import { computed, ref, shallowRef, onMounted, onBeforeUnmount } from 'vue'
import { root, fmt, csv, downloadJson, url, videoNo } from './research.js'
import { arms, metrics, validStudy, summarise, retrievalAgreement } from './retrieval.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import MatrixPlot from './MatrixPlot.vue'
import ForceGraph from './ForceGraph.vue'
import RetrievalStudy from './RetrievalStudy.vue'
import StageOverview from './StageOverview.vue'
import StageExample from './StageExample.vue'
import PhaseOverview from './PhaseOverview.vue'
import PhaseExample from './PhaseExample.vue'
const props = defineProps({ initial: String, phase: Boolean, stage: Boolean })
const followup = props.phase || props.stage
const labels = {
  ...arms,
  ...(props.stage ? { noState: '关闭图谱阶段输入' } : { noRotation: '关闭相位旋转' }),
  previous: '上轮真实图谱',
}
const sectionNumber = props.stage ? '6.8' : props.phase ? '6.7' : '6.6'
const totalModels = followup ? 20 : 15
const phaseBase = root + (props.stage ? 'static/teaching-stage-01/' : 'static/teaching-phase-01/')
const base = root + 'static/teaching-state-01/'
const tabs = {
  data: '原片筛选',
  graph: '经验图谱',
  train: '模型训练',
  validation: '验证集',
  test: followup ? '留出集复验' : '独立测试集',
}
const splits = {
  train: '训练集',
  validation: '验证集',
  test: followup ? '留出复验集' : '独立测试集',
}
const stages = {
  ...splits,
  no_operation: '缺少操作画面',
  low_support: '有效观测不足',
  quality: '轨迹质检未通过',
  duplicate: '重复原片',
}
const status = shallowRef(null),
  graph = shallowRef(null),
  sources = shallowRef([]),
  windows = shallowRef([]),
  results = shallowRef({})
const msg = ref(''),
  section = ref('data'),
  selected = ref(''),
  filter = ref(''),
  fold = ref('train'),
  seed = ref(42),
  order = ref(''),
  search = ref(''),
  measure = ref(props.stage ? 'dwell' : 'frequency')
let timer,
  disposed = false
const get = async (name, dir = base) => {
  const r = await fetch(dir + name + '.json' + (name === 'index' ? '?t=' + Date.now() : ''), {
    cache: 'no-store',
  })
  if (!r.ok) throw Error('无法读取 ' + name + ' (' + r.status + ')')
  return r.json()
}
const pending = new Set()
async function loadSection(f) {
  if (!status.value?.completed.includes(f) || results.value[f] || pending.has(f)) return
  pending.add(f)
  msg.value = ''
  try {
    const report = validStudy(
      await get(f, followup ? phaseBase : base),
      props.stage ? 'stage' : props.phase ? 'phase' : 'v3',
    )
    if (report.partition !== f) throw Error('评估集不匹配')
    const other = results.value[f === 'test' ? 'validation' : 'test']
    if (
      other &&
      (other.freeze !== report.freeze || (followup && other.fullLock !== report.fullLock))
    )
      throw Error('评估权重不一致，请刷新页面')
    results.value = { ...results.value, [f]: report }
  } catch (e) {
    if (section.value === f) msg.value = e.message
  } finally {
    pending.delete(f)
  }
}
function selectSection(f) {
  msg.value = ''
  section.value = f
  loadSection(f)
}
async function refresh() {
  try {
    const s = await get('index')
    if (followup) {
      const phaseStatus = await get('index', phaseBase)
      Object.assign(s, phaseStatus, { archive: phaseStatus.archive })
    }
    const first = !status.value
    if (s.graphReady && !graph.value) {
      const [g, ledger, rows] = await Promise.all(
        ['prior', 'sources', 'windows'].map((name) => get(name)),
      )
      sources.value = ledger
      windows.value = rows
      graph.value = g
      selected.value = rows.find((r) => r.split === 'train').code
    }
    status.value = s
    if (first && !s.completed.includes('test') && s.current) seed.value = s.current.seed
    if (first && props.initial && s.graphReady) {
      section.value =
        props.initial === 'test' && !s.completed.includes('test') ? 'train' : props.initial
    } else if (first && s.completed.includes('test')) section.value = 'test'
    if (first && followup && !s.completed.includes('test') && !props.initial)
      section.value = 'train'
    msg.value = ''
    await loadSection(section.value)
  } catch (e) {
    msg.value = e.message
  }
  if (!disposed && !status.value?.completed.includes('test')) timer = setTimeout(refresh, 18000)
}
onMounted(refresh)
onBeforeUnmount(() => {
  disposed = true
  clearTimeout(timer)
})
const progress = computed(() =>
  status.value.completed.includes('test')
    ? '独立评估已完成'
    : status.value.current
      ? '模型训练及评估'
      : status.value.graphReady
        ? '视觉编码'
        : '原片筛选及轨迹质检',
)
const dist = computed(() =>
  Object.entries(stages).map(([id, label]) => {
    const rows = sources.value.filter((r) => r.split === id)
    return {
      id,
      label,
      count: rows.length,
      total: rows.reduce((s, x) => s + x.kept, 0),
      candidates: rows.reduce((s, x) => s + x.candidates, 0),
    }
  }),
)
const ledgerCode = (r) => 'T' + String(r.number).padStart(4, '0')
const filtered = computed(() =>
  sources.value.filter(
    (r) =>
      (!order.value || r.split === order.value) &&
      (!search.value ||
        ledgerCode(r).includes(search.value.toUpperCase()) ||
        videoNo(r.id).includes(search.value) ||
        String(r.number).includes(search.value)),
  ),
)
const example = computed(() => windows.value.find((r) => r.code === selected.value))
const options = computed(() =>
  windows.value.filter(
    (r) => r.split === fold.value && (!filter.value || r.profile.rhythm === filter.value),
  ),
)
const rhythms = computed(() => [
  ...new Set(windows.value.filter((r) => r.split === fold.value).map((x) => x.profile.rhythm)),
])
function switchFold() {
  filter.value = ''
  choose()
}
function choose() {
  if (!options.value.length) filter.value = ''
  selected.value = options.value[0]?.code
}
function inspect(code) {
  const r = windows.value.find((r) => r.code === code)
  if (!r) return
  fold.value = r.split
  filter.value = ''
  selected.value = code
  section.value = 'graph'
  document.querySelector('main')?.scrollTo(0, 0)
  window.scrollTo(0, 0)
}
const modes = computed(() => Object.keys(status.value.modes).sort())
const distribution = computed(() => {
  const bank = windows.value.length ? windows.value.filter((r) => r.split === fold.value) : []
  return {
    x: rhythms.value,
    y: modes.value,
    values: modes.value.map((mode) =>
      rhythms.value.map(
        (k) => bank.filter((r) => r.mode === mode && r.profile.rhythm === k).length,
      ),
    ),
  }
})
const component = computed(() => {
  const r = example.value
  if (!r || r.split !== 'train') return null
  const edges = graph.value.edges.filter((x) => x.code === r.code && x.relation !== '时序演化')
  const ids = [...new Set(edges.flatMap((x) => [x.source, x.target]))]
  const kind = {
    情境: 'context',
    工艺边界: 'condition',
    动作: 'primitive',
    运动基元: 'track',
    节律簇: 'feature',
    窗口: 'video',
    模式: 'experience',
    方向线索: 'interpretation',
  }
  const nodes = ids.map((id) => {
    const n = graph.value.nodes.find((n) => n.id === id)
    const e = edges.find((x) => x.target === id && x.relation === '运动组成')
    return {
      kind: kind[n.kind] || 'feature',
      name: n.name,
      r: n.name.length >= 6 ? 55 : 42,
      value: e ? fmt(e.dwell, 2) + ' s' : '',
      title: n.kind + ' · ' + n.name,
    }
  })
  return {
    nodes,
    links: edges.map((e) => [ids.indexOf(e.source), ids.indexOf(e.target), e.relation]),
  }
})
const transitions = computed(() => {
  const table = Array.from({ length: 4 }, () => Array(4).fill(0))
  const labels = ['S1', 'S2', 'S3', 'S4']
  for (const e of graph.value.edges)
    if (e.code === selected.value && e.relation === '时序演化') table[e.i][e.j] = e.mass
  return { x: labels, y: labels, values: table }
})
const shot = computed(() => {
  const r = example.value
  const pts = r.xy.map(([x, y]) => [x, -y])
  return [
    {
      title: r.code + '　' + r.mode,
      xlabel: 'x / W',
      ylabel: '−y / H',
      equal: true,
      lines: [series('前 32 点', pts.slice(0, 32), 0), series('后 32 点', pts.slice(31), 1)],
    },
  ]
})
const curves = computed(() => {
  const active = (status.value.runs || []).filter((x) => x.seed === seed.value)
  const now = status.value.current
  if (now?.seed === seed.value && !active.some((x) => x.arm === now.arm))
    active.push({ ...now, validationLoss: now.validation })
  return ['losses', 'validationLoss'].map((k, j) => ({
    title: j ? '验证目标' : '训练目标',
    xlabel: 'Epoch',
    ylabel: 'Loss',
    integer: true,
    lines: active.map((x) =>
      series(
        labels[x.arm],
        x[k].map((v, i) => [i + 1, v]),
        Object.keys(labels).indexOf(x.arm),
      ),
    ),
  }))
})
const study = computed(() => results.value[section.value])
const groupBy = ref('rhythm')
const byMode = computed(() => {
  const d = study.value
  if (!d) return []
  return [...new Set(d.references.map((r) => r[groupBy.value]))].map((k) => {
    const idx = d.references.map((r, i) => (r[groupBy.value] === k ? i : -1)).filter((i) => i >= 0)
    const part = {
      ...d,
      references: idx.map((i) => d.references[i]),
      runs: d.runs.map((run) => ({ ...run, rows: idx.map((i) => run.rows[i]) })),
    }
    const s = summarise(part, true)
    return {
      name: k,
      windows: idx.length,
      videos: new Set(part.references.map((r) => r.source)).size,
      values: Object.keys(arms).map((a) => s[a][measure.value].avg),
    }
  })
})
function exportSources() {
  csv('teaching-source-ledger', [
    [
      'source_code',
      'catalog_number',
      'sha256',
      'group',
      'status',
      'frames',
      'candidates',
      'kept',
      'reasons',
      'unparsed_seconds',
    ],
    ...sources.value.map((r) => [
      ledgerCode(r),
      videoNo(r.id),
      r.sha256,
      r.sourceGroup,
      r.split,
      r.frames,
      r.candidates,
      r.kept,
      JSON.stringify(r.reasons),
      r.unparsed ?? 0,
    ]),
  ])
}
const flags = computed(() => sources.value.filter((r) => r.unparsed > 0.1))
const agreement = computed(() => ({
  x: [arms.real, arms.shuffled],
  y: ['操作模式', '操作节律'],
  values: ['mode', 'rhythm'].map((k) =>
    ['real', 'shuffled'].map((a) => retrievalAgreement(study.value, k, a)),
  ),
}))
const bands = computed(() => study.value?.paired[measure.value])
</script>
<template>
  <nav v-if="!initial || initial === 'data'" class="trial-tabs" aria-label="实验分类">
    <a href="#results">全部实验</a><a href="#results/retrieval">6.5　经验检索实验</a
    ><a href="#results/corpus" :aria-current="!followup ? 'page' : null">6.6　教学视频独立评估</a
    ><a href="#results/phase" :aria-current="phase ? 'page' : null">6.7　相位对齐实验</a>
    <a href="#results/stage" :aria-current="stage ? 'page' : null">6.8　动作阶段预测实验</a>
    <a href="#results/context">6.9　情境驱动的经验选择</a>
  </nav>
  <section class="prose teaching-study">
    <p v-if="msg" role="alert">{{ msg }}</p>
    <p v-else-if="!status" role="status">读取教学原片记录…</p>
    <template v-if="status">
      <div class="row menu">
        <button
          v-for="(text, id) in tabs"
          :disabled="
            (id === 'graph' && !graph) ||
            (['test', 'validation'].includes(id) && !status.completed.includes(id))
          "
          :aria-pressed="section === id"
          @click="selectSection(id)"
        >
          {{ text }}
        </button>
        <a
          v-if="status.completed.includes('test') && (!followup || status.archive)"
          class="textbtn"
          :href="
            stage
              ? phaseBase + 'Weld-RUA-stage-study.zip'
              : phase
                ? phaseBase + 'Weld-RUA-phase-study.zip'
                : base + 'Weld-RUA-teaching-study.zip'
          "
          download
          >下载结果包</a
        >
      </div>
      <div v-if="!status.completed.includes('test')" class="live" role="status">
        <b>{{ progress }}</b
        >　原片扫描 {{ status.scanned }} / {{ status.total }}　窗口质检
        {{ status.screened }} 部　入选候选 {{ status.candidates }} 段
        <span v-if="status.current"
          >　{{ labels[status.current.arm] }} · 种子 {{ status.current.seed }} · 第
          {{ status.current.epoch }} 轮</span
        ><progress
          :value="status.current ? (status.runs || []).length : status.screened"
          :max="status.current ? totalModels : status.total"
        />
      </div>
      <template v-if="section === 'data'">
        <h2>原片如何进入训练集？</h2>
        <p>
          教学目录共
          {{ status.total.toLocaleString() }}
          部原片，逐片核验哈希。结合时序画面解读筛出操作区间，追踪可见亮区中心。背景位移可估计的观测占比达到
          70%
          时才校正镜头平移。连续观测不足、位置跳变、形态不明或讲解冲突的窗口不参与训练。每部最多选三段，优先保留不同模式和节律。
        </p>
        <p>
          已质检 {{ status.screened }} 部，{{ status.eligible }} 部产生
          {{ status.candidates }} 个候选窗口，累计检查
          {{ status.frames.toLocaleString() }} 帧。<span v-if="graph"
            >最终纳入 {{ sources.filter((r) => r.kept).length }} 部原片的
            {{ windows.length }} 个窗口，其中
            {{ windows.filter((r) => r.cue).length }}
            个带有匹配的讲解片段。原片哈希及重复帧指纹用于分组。先导实验涉及的原片只能进入训练集。</span
          >
        </p>
        <div v-if="graph" class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>原片去向</th>
                <th>原片数</th>
                <th>候选窗口</th>
                <th>入选窗口</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in dist">
                <th>{{ r.label }}</th>
                <td>{{ r.count }}</td>
                <td>{{ r.candidates }}</td>
                <td>{{ r.total }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p v-if="flags.length">
          {{ flags.length }} 部原片的画面解析未覆盖全长，未解析的
          {{
            fmt(
              flags.reduce((n, r) => n + r.unparsed, 0),
              1,
            )
          }}
          秒未参与取样。
        </p>
        <h2>节律为何集中到单一类别？</h2>
        <p>
          旧训练集来自四部教学原片。规则将“频率达到 0.65 Hz”和“累计换向至少五次”设为任选其一，{{
            status.legacy.length
          }}
          段全部达到次数条件，其中
          {{ status.legacy.filter((r) => r.osc_freq_hz < 0.65).length }}
          段低于频率条件。长片段和抖动都可能增加换向计数。用新规则重算原有 19 个窗口，12
          个属于非周期调节，4 个属于低频往复，3 个属于高频往复。
        </p>
        <p>
          新规则先用峰值显著性剔除微小反转，再检验周期离散度及频谱集中度。只有通过周期检验的窗口才按
          0.65 Hz 分档。其余窗口按持续低速时间及推进方向区分。标签是视觉测量推断，尚无独立专家标注。
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>候选节律</th>
                <th v-for="(v, k) in status.rhythms">{{ k }}</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>筛选前候选</th>
                <td v-for="v in status.rhythms">{{ v }}</td>
              </tr>
              <tr v-for="(label, id) in splits">
                <th>{{ label }}</th>
                <td v-for="(v, k) in status.rhythms">
                  {{ windows.filter((r) => r.split === id && r.profile.rhythm === k).length }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <details v-if="graph">
          <summary>原片去向明细 · {{ sources.length }} 部</summary>
          <div class="row">
            <input v-model.trim="search" placeholder="原片编号" aria-label="原片编号" /><select
              v-model="order"
            >
              <option value="">全部去向</option>
              <option v-for="(label, k) in stages" :value="k">{{ label }}</option></select
            ><button class="textbtn" @click="exportSources">导出全量 CSV</button>
          </div>
          <div class="study-scroll ledger">
            <table class="research-table">
              <thead>
                <tr>
                  <th>原片编号</th>
                  <th>目录编号</th>
                  <th>去向</th>
                  <th>帧数</th>
                  <th>候选</th>
                  <th>保留</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="r in filtered" :key="r.id">
                  <td>
                    <button
                      v-if="r.kept"
                      class="textbtn"
                      @click="inspect(windows.find((w) => w.video === r.id).code)"
                    >
                      {{ ledgerCode(r) }}</button
                    ><span v-else>{{ ledgerCode(r) }}</span>
                  </td>
                  <td>{{ videoNo(r.id) }}</td>
                  <td>{{ stages[r.split] }}</td>
                  <td>{{ r.frames }}</td>
                  <td>{{ r.candidates }}</td>
                  <td>{{ r.kept }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </details>
      </template>
      <template v-else-if="section === 'graph' && graph">
        <div class="row">
          <label
            >集合
            <select v-model="fold" @change="switchFold">
              <option v-for="(name, k) in splits" :value="k">{{ name }}</option>
            </select></label
          >
          <label
            >节律
            <select v-model="filter" @change="choose">
              <option value="">全部节律</option>
              <option v-for="r in rhythms">{{ r }}</option>
            </select></label
          >
          <label
            >窗口
            <select v-model="selected">
              <option v-for="r in options" :value="r.code">{{ r.code }} · {{ r.mode }}</option>
            </select></label
          >
          <button class="textbtn" @click="downloadJson('teaching-prior', graph)">
            训练图谱 JSON
          </button>
          <button class="textbtn" @click="downloadJson('teaching-windows', windows)">
            全部窗口 JSON
          </button>
        </div>
        <p>
          经验库仅使用训练原片，共 {{ graph.nodes.length }} 个节点、{{
            graph.edges.length.toLocaleString()
          }}
          条带窗口编号的关系。验证和测试样本只用于查询及评估。
        </p>
        <div v-if="example" class="evidence">
          <div>
            <video
              :key="selected"
              controls
              playsinline
              preload="metadata"
              :src="
                url('video', { id: example.video }) +
                '#t=' +
                example.times[0] +
                ',' +
                example.times[63]
              "
            ></video>
            <p>
              原片 {{ example.code.split('-')[0] }} · 目录 {{ videoNo(example.video) }}　{{
                fmt(example.times[0])
              }}–{{ fmt(example.times[63]) }}
              s
            </p>
          </div>
          <div>
            <Plate :panels="shot" :columns="1" />
            <p>
              {{ example.profile.rhythm }}　{{ example.observations }} 个观测点　<span
                v-if="example.profile.regular"
                >周期频率 {{ fmt(example.profile.cycleHz) }} Hz　</span
              >低速占比 {{ fmt(100 * example.profile.dwell, 1) }}%
            </p>
            <p>
              有效覆盖 {{ fmt(100 * Math.min(1, example.coverage), 1) }}%　{{
                example.support >= 0.7 ? '已校正背景平移' : '原始画面坐标'
              }}　轨迹噪声 {{ fmt(example.noise, 2) }} px
            </p>
            <p>{{ example.evidence }}</p>
            <p v-if="example.cue">讲解摘录　{{ example.cue }}</p>
          </div>
        </div>
        <ForceGraph
          v-if="component"
          :key="selected"
          :graph="component"
          :title="'训练路径 · ' + selected"
        />
        <Pane v-if="component" title="运动基元转移" name="posterior" graphic
          ><MatrixPlot :chart="transitions" :decimals="2" /><template #caption
            >Fig.
            {{
              sectionNumber
            }}d　当前训练窗口中各状态间的预期转移次数，行表示起始状态，列表示后继状态。</template
          ></Pane
        >
        <Pane title="操作模式的节律分布" name="rhythm-count" graphic
          ><MatrixPlot :chart="distribution" integer /><template #caption
            >Fig. {{ sectionNumber }}e　{{
              splits[fold]
            }}中的入选窗口数。形态证据不充分时保留周期摆动或间歇调整的粗粒度标签。</template
          ></Pane
        >
      </template>
      <template v-else-if="section === 'train'">
        <template v-if="stage">
          <h2>动作阶段驱动的连续调速</h2>
          <p>
            由前 32 点估计当前运动状态。沿三条训练路径的状态转移矩阵往前推算 32
            步，将状态概率、示范阶段和速度送入阶段预测器。模型分配低速时段，按推进和换向概率调节其余步长，再累积位移生成轨迹。
          </p>
          <p>
            真实图谱、打乱图谱、无图谱各训练五次。第四组只移除图谱送给阶段预测器的特征，保留历史观测、路径向量和相位参考。每次训练
            20 轮，依据验证集损失选轮。全部 20 份权重锁定后才计算留出误差。
          </p>
        </template>
        <template v-else-if="phase">
          <h2>相位条件下的连续动作生成</h2>
          <p>
            用观测前 32
            点确定当前摆动的主频和相位。对三条训练示范分别估计横向谐波，在衔接点旋转到当前相位，再按匹配权重和周期可信度合成动作参考。周期证据不足时关闭对应的横向参考。
          </p>
          <p>
            真实、打乱、无图三组共享平滑解码器、幅度损失和节律损失。额外一组只关闭相位旋转，保留同一批示范及频率匹配。每组五个种子，每次训练
            20 轮，按验证损失选轮，锁定权重后评估。复用 6.6 的留出原片。
          </p>
        </template>
        <template v-else>
          <h2>按原片隔离的连续预测</h2>
          <p>
            模型读取观测前缀内的图像和前 32
            个轨迹点，按当前速度、节律和状态转移召回三部不同训练原片中的示范。路径向量加入注意力层，局部参考位移进入逐点门控解码器。训练目标加入横向四分位距误差和逐点速度误差。
          </p>
          <p>
            每个随机种子下三组采用相同初始化和批次顺序，分别更新末层低秩适配器及连续解码器。每轮记录验证损失，在
            20 轮中选择验证损失最低的权重。所有模型锁定后才评估独立测试集。<span
              v-if="status.completed.includes('test')"
              >15 份模型均在第 4–11 轮达到最小验证损失，平均值为 1.848，第 20 轮升至 1.919。</span
            >
          </p>
        </template>
        <div class="row">
          <label
            >种子
            <select v-model="seed">
              <option v-for="s in [17, 29, 42, 73, 101]" :value="s">{{ s }}</option>
            </select></label
          ><span>已保存 {{ status.runs?.length || 0 }} / {{ totalModels }} 份权重</span>
        </div>
        <Pane v-if="curves[0].lines.length" title="训练收敛" name="training" graphic
          ><Plate :panels="curves" :columns="2" /><template #caption
            >Fig. {{ sectionNumber }}f　种子 {{ seed }}，各组采用相同的组合目标。</template
          ></Pane
        >
        <div v-if="status.runs?.length" class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>条件</th>
                <th>种子</th>
                <th>选定轮次</th>
                <th>验证损失</th>
                <th>训练 / s</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in status.runs">
                <th>{{ labels[r.arm] }}</th>
                <td>{{ r.seed }}</td>
                <td>{{ r.epoch }}</td>
                <td>{{ fmt(r.validationLoss[r.epoch - 1], 4) }}</td>
                <td>{{ fmt(r.seconds, 1) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
      <p v-else-if="!study && !msg" role="status">正在读取逐窗预测…</p>
      <template v-else-if="study">
        <RetrievalStudy :key="section" :study="study" @inspect="inspect">
          <template #phase-example="slot">
            <StageExample v-if="stage" v-bind="slot" />
            <PhaseExample v-if="phase" v-bind="slot" />
          </template>
          <template #channels="{ macro }">
            <p v-if="phase && macro && study.partition === 'test'">
              固定权重时，关闭路径向量使停留误差从 0.536 降至 0.512 s，同时低速错时率从 34.43% 降至
              33.44%。只关闭动作参考时停留误差升至 0.542
              s。路径向量对停留预测可能有干扰，仍需单独重训验证。
            </p>
          </template>
          <template #interpretation="{ macro }">
            <StageOverview v-if="stage" :study="study" :macro="macro" />
            <PhaseOverview v-if="phase" :study="study" :macro="macro" />
            <h2>跨原片的收益是否稳定？</h2>
            <p v-if="stage">
              所有区间始终以原片为统计单位。本轮复用 6.7
              的留出集，比较上轮时包含解码器及训练目标的变化。关闭图谱阶段输入重训用于单独检验这条输入通道。
              <span v-if="study.partition === 'test'"
                >相较无图组，真实图谱的平均位置误差降低 1.78%，路程误差降低
                3.62%。但相较打乱图谱，两者差值的区间都包含零，摆幅误差还增加了
                6.51%。本轮未观察到稳定的图谱增益。</span
              >
            </p>
            <p v-else-if="phase">
              以下区间固定按原片等权计算，未校正多重比较。上一轮还使用了不同的解码器和损失，关闭旋转重训用于分离旋转的贡献。
              <span v-if="study.partition === 'test'"
                >相对无图组，平均位置误差下降 1.16%，仅半数原片改善。终点误差下降
                3.16%，但对打乱图谱的优势不确定。停留误差增加
                12.03%，五个种子均退化。相对关闭旋转组，七个差值的区间均包含零。</span
              >
            </p>
            <p v-else-if="study.partition === 'validation'">
              本组原片用于选取权重。相比无图组，真实图谱在验证集的路程误差降低
              10.51%，但位置、摆幅、频率和停留时长误差均未下降。独立测试集另行报告。
            </p>
            <p v-else>
              按原片等权，与无图组相比，真实图谱的路程误差降低
              6.01%，但平均位置、摆幅、频率和停留时长误差分别增加 1.57%、3.13%、7.61% 和
              4.23%。七项指标相对两个对照的配对区间都包含零。当前实验未发现图谱能稳定改善连续动作预测。
            </p>
            <div class="row">
              <label
                >误差
                <select v-model="measure">
                  <option v-for="([name], k) in metrics" :value="k">{{ name }}</option>
                </select></label
              ><span>按原片等权 · 5,000 次配对重采样</span>
            </div>
            <div class="study-scroll">
              <table class="research-table">
                <thead>
                  <tr>
                    <th>对照组</th>
                    <th>对照误差 − 真实图谱误差</th>
                    <th>95% 区间</th>
                    <th>改善原片数</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(b, k) in bands">
                    <th>{{ labels[k] }}</th>
                    <td>{{ fmt(b.delta, 5) }}</td>
                    <td>[{{ fmt(b.lo, 5) }}, {{ fmt(b.hi, 5) }}]</td>
                    <td>{{ b.wins }} / {{ b.n }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p>
              先按原片合并同片窗口和五个种子的误差。区间跨过零时，当前样本无法确定改善方向。该区间衡量原片差异，未对多个指标做校正。
            </p>
            <Pane title="当前状态能否找回相似示范？" name="teaching-retrieval-support" graphic>
              <MatrixPlot :chart="agreement" :decimals="2" label="同类示范的检索权重 / %" />
              <template #caption
                >Fig.
                {{
                  sectionNumber
                }}g　将三条检索路径中与目标同类的权重相加，按原片等权汇总。整窗标签仅用于事后核对。该指标衡量检索关联性，不代表动作生成精度。</template
              >
            </Pane>
            <p v-if="!followup && study.partition === 'test'">
              在自动标签下，真实图谱比打乱组给同类模式多分配 19.42 个百分点的权重，给同类节律多分配
              13.99 个百分点。分组查看时，高频往复的频率误差低于无图组，间歇停留和非周期调节则更高。
            </p>
            <details>
              <summary>分组误差 · {{ metrics[measure][0] }}</summary>
              <p>同一原片可贡献多个类别。小样本分组仅用于定位误差来源。</p>
              <label
                >分组依据　<select v-model="groupBy">
                  <option value="rhythm">操作节律</option>
                  <option value="mode">操作模式</option>
                </select></label
              >
              <div class="study-scroll">
                <table class="research-table">
                  <thead>
                    <tr>
                      <th>{{ groupBy === 'rhythm' ? '节律' : '模式' }}</th>
                      <th>原片</th>
                      <th>窗口</th>
                      <th v-for="a in arms">{{ a }}</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr v-for="r in byMode">
                      <th>{{ r.name }}</th>
                      <td>{{ r.videos }}</td>
                      <td>{{ r.windows }}</td>
                      <td v-for="v in r.values">{{ fmt(v, 5) }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </details>
          </template>
        </RetrievalStudy>
      </template>
    </template>
  </section>
</template>
<style scoped>
.teaching-study .row {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px 20px;
  margin: 16px 0;
}
.menu button {
  background: #f2f6f9;
  border: 1px solid #cad8e6;
  color: #124366;
  padding: 7px 16px;
  cursor: pointer;
}
.menu button[aria-pressed='true'] {
  background: #006bad;
  color: white;
  border-color: #006bad;
}
.menu button:disabled {
  opacity: 0.5;
  cursor: default;
}
.teaching-study .live {
  padding: 12px 16px;
  background: #f1f7fc;
  color: #1a4369;
}
.live progress {
  width: 100%;
  height: 10px;
  display: block;
  margin-top: 10px;
  accent-color: #0072bd;
}
.teaching-study td,
.teaching-study th {
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
.ledger {
  max-height: 410px;
  overflow: auto;
}
.ledger thead {
  position: sticky;
  top: 0;
  background: #f2f6fa;
}
.teaching-study summary {
  cursor: pointer;
  color: #0068ab;
  font-weight: 600;
  padding: 12px 0;
}
.evidence {
  display: grid;
  grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.2fr);
  gap: 22px;
  text-align: center;
  margin: 12px 0;
}
.evidence video {
  max-width: 100%;
  max-height: 365px;
  width: auto;
  height: auto;
  display: block;
  margin: auto;
}
.evidence p {
  font-size: 15px;
}
@media (max-width: 790px) {
  .evidence {
    grid-template-columns: minmax(0, 1fr);
  }
}
</style>
