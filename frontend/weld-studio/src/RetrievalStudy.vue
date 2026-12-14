<script setup>
import { computed, ref, shallowRef, onMounted } from 'vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import MatrixPlot from './MatrixPlot.vue'
import { series } from './paper.js'
import { fmt, csv, downloadJson, root } from './research.js'
import { arms, metrics, mean, summarise, compare, validStudy, exportRows } from './retrieval.js'

const props = defineProps({ study: Object })
const emit = defineEmits(['inspect'])
const phase = !!props.study?.rotationRuns
const stage = !!props.study?.stageRuns
const fig = stage ? '6.8' : phase ? '6.7' : props.study ? '6.6' : '6.5'
const versions = { v2: '节律检索', v1: '轨迹检索' }
const records = shallowRef({}),
  issues = ref({}),
  version = ref(props.study ? 'v3' : 'v2')
const seed = ref(42),
  windowId = ref(0),
  metric = ref(stage ? 'dwell' : 'frequency'),
  macro = ref(!!props.study)
const keys = Object.keys(arms),
  colors = [0, 1, 3]
const d = computed(() => props.study || records.value[version.value])
onMounted(async () => {
  if (props.study) return
  await Promise.all(
    Object.keys(versions).map(async (v) => {
      try {
        const response = await fetch(root + 'static/state-retrieval/' + v + '-eval.json', {
          cache: 'no-cache',
        })
        if (!response.ok) throw Error('无法读取实验数据 HTTP ' + response.status)
        const doc = validStudy(await response.json(), v)
        records.value = { ...records.value, [v]: doc }
      } catch (e) {
        issues.value[v] = e.message
      }
    }),
  )
})
const exportName = computed(() => d.value.schema + (props.study ? '-' + d.value.partition : ''))
const summary = computed(() => summarise(d.value, macro.value))
const pathOnly = computed(() => summarise(d.value, macro.value, 'pathOnly').real)
const guideOnly = computed(() => summarise(d.value, macro.value, 'guideOnly').real)
const stylesByGroup = computed(() => {
  const data = d.value
  return ['amplitude', 'frequency', 'dwell'].map((k) => {
    const group = (rows) => {
      const scores = rows.map((r) => r.style[k])
      if (!macro.value) return mean(scores)
      const sources = data.references.map((r) => r.source)
      return mean([...new Set(sources)].map((g) => mean(scores.filter((_, i) => sources[i] === g))))
    }
    const actual = group(data.references)
    const forecasts = keys.map((arm) =>
      mean(data.runs.filter((r) => r.arm === arm).map((r) => group(r.rows))),
    )
    return { label: metrics[k][0], actual, forecasts, bias: forecasts[0] - actual }
  })
})
const stateOnly = computed(() => summarise(d.value, macro.value, 'stateOnly').real)
const muteState = computed(() => summarise(d.value, macro.value, 'muteState').real)
const masked = computed(() => summarise(d.value, macro.value, 'masked'))
const target = computed(() => d.value.references[windowId.value])
const selected = computed(() =>
  keys.map((arm) => d.value.runs.find((r) => r.arm === arm && r.seed === seed.value)),
)
const samples = computed(() => selected.value.map((r) => r.rows[windowId.value]))
const sourceCount = computed(() => new Set(d.value.references.map((r) => r.source)).size)
const repeat = computed(() =>
  Math.max(
    ...d.value.references.map(
      (r) => d.value.references.filter((x) => x.source === r.source).length,
    ),
  ),
)
const show = (s, k) => fmt(s.avg, metrics[k][1]) + ' ± ' + fmt(s.sd, metrics[k][1])
function effect(arm, k) {
  const { gain, wins } = compare(summary.value.real[k], summary.value[arm][k])
  return (
    (gain === null ? '—' : (gain > 0 ? '+' : '') + fmt(gain, 1) + '%') +
    ' · ' +
    wins +
    '/' +
    d.value.seeds.length
  )
}
function best(arm, k) {
  return summary.value[arm][k].avg === Math.min(...keys.map((key) => summary.value[key][k].avg))
}
const groupStart = computed(() => Math.floor(windowId.value / 7) * 7)
const matrix = computed(() => ({
  x: d.value.references.slice(groupStart.value, groupStart.value + 7).map((r) => r.code),
  y: Object.values(arms),
  values: keys.map((arm) =>
    d.value.references
      .slice(groupStart.value, groupStart.value + 7)
      .map((r, i) =>
        mean(
          d.value.runs
            .filter((v) => v.arm === arm)
            .map((v) => v.rows[i + groupStart.value].metrics[metric.value]),
        ),
      ),
  ),
}))
const histories = computed(() => [
  {
    title: '训练目标',
    xlabel: 'Epoch',
    ylabel: 'Loss',
    integer: true,
    lines: selected.value.map((r, i) =>
      series(
        arms[r.arm],
        r.losses.map((v, j) => [j + 1, v]),
        colors[i],
      ),
    ),
  },
  {
    title: '独立重训',
    xlabel: '种子序号',
    ylabel: metrics[metric.value][0],
    integer: true,
    xticks: d.value.seeds.map((seed, i) => ({ value: i + 1, label: String(seed) })),
    lines: keys.map((arm, i) =>
      series(
        arms[arm],
        summary.value[arm][metric.value].values.map((v, j) => [j + 1, v]),
        colors[i],
      ),
    ),
  },
])
const traces = computed(() => {
  const { xy, times, style } = target.value,
    t = times.slice(31).map((x) => x - times[31])
  const paths = [xy.slice(31), ...samples.value.map((r) => [xy[31], ...r.pred])]
  const styles = [style, ...samples.value.map((r) => r.style)]
  const curves = (fn) =>
    ['示范参照', ...Object.values(arms)].map((name, i) =>
      series(name, fn(i), [2, ...colors][i], i === 0 ? { dash: '', width: 2.8 } : {}),
    )
  return [
    {
      title: '图像平面轨迹',
      xlabel: 'x / W',
      ylabel: '−y / H',
      equal: true,
      lines: [
        series(
          '观测前缀',
          xy.slice(0, 32).map(([x, y]) => [x, -y]),
          4,
          { dash: '' },
        ),
        ...curves((i) => paths[i].map(([x, y]) => [x, -y])),
      ],
    },
    {
      title: '横向摆动',
      xlabel: 't / s',
      ylabel: '位移 / %D',
      lines: curves((i) => styles[i].signal.map((v, j) => [t[j], v])),
    },
    {
      title: '低速停留累积',
      xlabel: 't / s',
      ylabel: '停留 / s',
      lines: curves((i) => {
        let sum = 0
        return t.map((s, j) => [s, (sum += j && styles[i].slow[j - 1] ? s - t[j - 1] : 0)])
      }),
    },
    {
      title: '逐点位置误差',
      xlabel: 't / s',
      ylabel: '归一化距离',
      lines: curves((i) =>
        paths[i]
          .slice(1)
          .map(([x, y], j) => [t[j + 1], Math.hypot(x - xy[32 + j][0], y - xy[32 + j][1])]),
      ).slice(1),
    },
  ]
})
const evidence = computed(() =>
  samples.value
    .slice(0, 2)
    .flatMap((r, i) =>
      r.retrieved.map((item, j) => ({ ...item, arm: arms[keys[i]], rank: j + 1 })),
    ),
)
const profile = computed(() => [
  { arm: '示范参照', style: target.value.style },
  ...samples.value.map((r, i) => ({ arm: arms[keys[i]], style: r.style })),
])
const method = computed(() =>
  version.value === 'v2'
    ? '在经验路径上记录摆幅、换向频率、低速占比和平均速度。按观测时长换算频率，采用邻居谱幅和当前相位合成局部参考。'
    : '将邻居后续位移投影到各自的推进坐标系，按检索权重求和，用当前窗口的尺度和方向还原。',
)
</script>
<template>
  <nav v-if="!study" class="trial-tabs" aria-label="实验分类">
    <a href="#results">全部实验</a><a href="#results/case">6.1　案例分析</a
    ><a href="#results/ablation">6.2　消融实验</a><a href="#results/comparison">6.3　对比实验</a
    ><a href="#results/direction">6.4　方向校正实验</a
    ><a href="#results/retrieval" aria-current="page">6.5　经验检索实验</a
    ><a href="#results/corpus">6.6　教学视频独立评估</a
    ><a href="#results/phase">6.7　相位对齐实验</a
    ><a href="#results/stage">6.8　动作阶段预测实验</a>
    <a href="#results/context">6.9　情境驱动的经验选择</a>
  </nav>
  <section class="prose retrieval">
    <div class="agent-row">
      <label v-if="!study"
        >检索方式
        <select v-model="version">
          <option v-for="(label, key) in versions" :value="key">
            {{ label }} · {{ key.toUpperCase() }}
          </option>
        </select></label
      >
      <label
        >统计单位
        <select v-model="macro">
          <option :value="false">窗口等权</option>
          <option :value="true">原片等权</option>
        </select></label
      >
      <template v-if="d">
        <button class="textbtn" @click="csv(exportName + '-metrics', exportRows(d))">
          逐窗指标 CSV
        </button>
        <button class="textbtn" @click="downloadJson(exportName, d)">预测及检索记录 JSON</button>
      </template>
    </div>
    <p v-if="issues[version]" role="alert">{{ issues[version] }}</p>
    <p v-else-if="!d" role="status">正在读取训练记录…</p>
    <template v-else>
      <h2>对比实验　状态检索的预测收益</h2>
      <p v-if="study">
        检索库来自 {{ d.trainSources }} 部教学原片的 {{ d.train }} 个训练窗口。当前{{
          d.partition === 'test' ? (phase || stage ? '留出复验' : '独立测试') : '验证'
        }}集来自 {{ sourceCount }} 部原片，共 {{ d.validation }} 个窗口。每组训练
        {{ d.seeds.length }} 次，依据验证损失选轮次，冻结权重后评估。
      </p>
      <p v-else>
        从 {{ d.trainSources }} 部原片的 {{ d.train }} 个窗口建立训练图，另取
        {{ sourceCount }} 部原片的 {{ d.validation }} 个窗口验证。模型观测前 32 点，生成后 32
        点。每组按同一组 {{ d.seeds.length }} 个种子从基础权重重新训练，统一取第 {{ d.epochs }} 轮。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>误差 ↓</th>
              <th v-for="a in arms">{{ a }}</th>
              <th>相对打乱 · 胜次</th>
              <th>相对无图 · 胜次</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="([label], k) in metrics" :key="k">
              <th>
                <button class="textbtn" @click="metric = k">{{ label }}</button>
              </th>
              <td v-for="a in keys" :class="{ minimum: best(a, k) }">
                {{ show(summary[a][k], k) }}
              </td>
              <td v-for="a in keys.slice(1)">{{ effect(a, k) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="note">
        均值 ± 种子间样本标准差。正值表示真实图谱降低误差，胜次按相同种子逐一比较。{{
          repeat
        }}
        个窗口为单部原片最高入选数，原片等权时先对片内取均值。<span v-if="!study"
          >两轮使用同一验证集，第二轮根据首轮观察改进。</span
        >
      </p>
      <slot name="interpretation" v-if="study" :macro="macro" />
      <p v-else-if="version === 'v2'">
        真实图谱的频率误差均值最低，摆幅和位置误差仍高于无图组。按窗口等权，打乱组的停留时长误差最低。按原片等权，真实图谱在停留时长上领先，但只有两次优于打乱组。当前证据不足以确认正确的图关系带来稳定收益。
      </p>
      <p v-else>
        直接混合示范位移时，真实图谱的频率误差按窗口平均较低，按原片平均却超过无图组。训练路径的节律类别全部相同，单一类别无法区分不同示范的快慢。第二轮引入连续节律属性。
      </p>
      <details>
        <summary>实验设计及指标定义</summary>
        <p v-if="study">
          按前缀速度、状态后验及节律特征召回候选，再按邻域一致性打分，选取三个不同来源的示范。打乱组在训练原片间错配整条经验路径，保留状态检索键。两组都排除查询原片及可能映射回该原片的路径。无图组清零两路输入。统计单位默认为原片。
        </p>
        <p v-else>
          真实图谱保留自动提取的路径。打乱组在每部训练原片内部将检索键错配到另一条完整的路径，关系、节律和参考动作一起移动，每个种子的映射固定。无图组将经验向量和参考动作置零。三组共享观测、网络结构、训练目标和批次顺序，各自更新参数。
        </p>
        <p v-if="!study">
          根据速度、转向和隐状态转移分布查询训练图，排除同源片段，融合状态匹配得分和图邻域投票，取前三条路径。{{
            method
          }}
          视觉语言主干的末层通过低秩适配读入三个条件向量。连续解码器逐点学习参考动作权重，优化位置、终点、摆幅、频谱及低速停留损失。
        </p>
        <p>
          ADE 和 FDE 分别是图像坐标 (x/W, y/H) 上的平均和末点欧氏误差。D
          为画面对角线。摆幅用去趋势横移的四分位距，频率用平滑后的有效换向次数除以两倍时长。停留累计低于前缀速度中位数
          48% 的时间，速度阈值下限为 0.0001
          D/s。错时率为低速状态不一致的时长占比。运动参照来自二维视觉跟踪。
        </p>
        <p>
          {{ d.corpus }} · {{ d.gpu }} · Batch {{ d.batch }} · 每组
          {{ d.runs[0].parameters.toLocaleString() }} 个可训练参数
        </p>
      </details>
      <h2>模型复现了哪些动作特征？</h2>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>特征均值</th>
              <th>示范参照</th>
              <th v-for="a in arms">{{ a }}</th>
              <th>真实图谱偏差</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in stylesByGroup">
              <th>{{ r.label }}</th>
              <td>{{ fmt(r.actual, 3) }}</td>
              <td v-for="v in r.forecasts">{{ fmt(v, 3) }}</td>
              <td>{{ r.bias > 0 ? '+' : '' }}{{ fmt(r.bias, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="note">
        偏差为预测均值减去示范均值，正负误差可相互抵消。各窗口的绝对误差见下方热图。
      </p>
      <h2>检索收益来自哪些窗口？</h2>
      <label v-if="study"
        >窗口组
        <select :value="groupStart" @change="windowId = Number($event.target.value)">
          <option v-for="n in Math.ceil(d.references.length / 7)" :value="7 * (n - 1)">
            {{ d.references[7 * (n - 1)].code }} 至
            {{ d.references[Math.min(n * 7, d.references.length) - 1].code }}
          </option>
        </select></label
      >
      <div class="agent-row">
        <label
          >误差指标
          <select v-model="metric">
            <option v-for="([label], k) in metrics" :value="k">{{ label }}</option>
          </select></label
        >
        <label
          >随机种子
          <select v-model="seed">
            <option v-for="s in d.seeds" :value="s">{{ s }}</option>
          </select></label
        >
      </div>
      <Pane title="训练收敛及重训差异" :name="d.schema + '-loss-' + seed + '-' + metric" graphic>
        <Plate :panels="histories" :columns="2" />
        <template #caption
          >Fig. {{ fig }}a　左图为种子 {{ seed }} 的训练损失。右图逐次报告{{
            macro ? '原片' : '窗口'
          }}等权误差，横轴标出五个随机种子。</template
        >
      </Pane>
      <Pane
        :title="'逐窗误差 · ' + metrics[metric][0]"
        :name="d.schema + '-windows-' + metric"
        graphic
      >
        <MatrixPlot :chart="matrix" :decimals="metrics[metric][1]" :label="metrics[metric][0]" />
        <template #caption
          >Fig. {{ fig }}b　每列对应一个评估窗口，单元格为五次独立训练的均值。</template
        >
      </Pane>
      <h2>当前状态检索了哪些示范？</h2>
      <p v-if="study">
        {{ target.mode }} · {{ target.rhythm }}　<button
          class="textbtn"
          @click="emit('inspect', target.code)"
        >
          查看原片
        </button>
      </p>
      <div class="agent-row">
        <label
          >评估窗口
          <select v-model="windowId">
            <option v-for="(r, i) in d.references" :value="i">{{ r.code }}</option>
          </select></label
        >
        <label
          >随机种子
          <select v-model="seed">
            <option v-for="s in d.seeds" :value="s">{{ s }}</option>
          </select></label
        >
        <span
          >观测 {{ fmt(target.times[0]) }}–{{ fmt(target.times[31]) }} s　预测至
          {{ fmt(target.times[63]) }} s</span
        >
      </div>
      <slot name="phase-example" :obs="target" :sample="samples[0]" :seed="seed" />
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>条件</th>
              <th>排序</th>
              <th>检索键</th>
              <th>实际路径</th>
              <th>权重</th>
              <th>操作情境</th>
              <th>动作模式</th>
              <th v-if="study">操作节律</th>
              <th v-if="target.query">换向频率 / Hz</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="item in evidence">
              <th>{{ item.arm }}</th>
              <td>{{ item.rank }}</td>
              <td>{{ item.key }}</td>
              <td>
                <button v-if="study" class="textbtn" @click="emit('inspect', item.path)">
                  {{ item.path }}</button
                ><template v-else>{{ item.path }}</template>
              </td>
              <td>{{ fmt(item.weight * 100, 1) }}%</td>
              <td>{{ item.labels['处于'] }}</td>
              <td>{{ item.labels['体现'] }}</td>
              <td v-if="study">{{ item.labels['节律特征'] }}</td>
              <td v-if="target.query">{{ fmt(item.rhythm[1], 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="target.query" class="note">
        当前前缀的检索特征　摆幅 {{ fmt(Math.exp(target.query[0]) * 100, 3) }} %D　换向频率
        {{ fmt(target.query[1], 3) }} Hz　低速占比 {{ fmt(target.query[2] * 100, 1) }}%　速度
        {{ fmt(Math.exp(target.query[3]) * 100, 2) }} %D/s
      </p>
      <Pane title="连续动作复现" :name="d.schema + '-' + target.code + '-' + seed" graphic>
        <Plate :panels="traces" :columns="2" />
        <template #caption
          >Fig. {{ fig }}c　{{ target.code }}，种子
          {{
            seed
          }}。以最后一个观测点为时间零点。图像纵坐标取负以保留画面朝向。灰线仅表示已知观测。</template
        >
      </Pane>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>观测及预测值</th>
              <th>摆幅 / %D</th>
              <th>频率 / Hz</th>
              <th>低速停留 / s</th>
              <th>路程 / %D</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="p in profile">
              <th>{{ p.arm }}</th>
              <td v-for="k in ['amplitude', 'frequency', 'dwell', 'travel']">
                {{ fmt(p.style[k], 3) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <h2>消融实验　经验输入的通道贡献</h2>
      <p>
        固定真实图谱组的权重、检索排序和输入观测，分别屏蔽{{
          stage ? '三' : '两'
        }}个输入通道。同时关闭时，当前窗口的轨迹平均改变
        {{
          fmt(samples[0].response, 5)
        }}。下表汇总当前集合的全部窗口和种子，单列独立训练的无图模型。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>误差 ↓</th>
              <th>正常检索</th>
              <th>仅路径向量</th>
              <th>仅动作参考</th>
              <th v-if="stage">仅阶段输入</th>
              <th v-if="stage">关闭阶段输入</th>
              <th>同时关闭</th>
              <th>无图重训</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="([label], k) in metrics">
              <th>{{ label }}</th>
              <td>{{ show(summary.real[k], k) }}</td>
              <td>{{ show(pathOnly[k], k) }}</td>
              <td>{{ show(guideOnly[k], k) }}</td>
              <td v-if="stage">{{ show(stateOnly[k], k) }}</td>
              <td v-if="stage">{{ show(muteState[k], k) }}</td>
              <td>{{ show(masked.real[k], k) }}</td>
              <td>{{ show(summary.none[k], k) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-if="study && !phase && !stage && d.partition === 'test' && macro">
        固定真实图谱组权重时，两路输入全开、只保留路径向量、只保留动作参考、同时关闭时的频率误差依次为
        0.535、0.522、0.530、0.517 Hz。关闭两路后频率误差下降，路程误差却从 4.965 增至 5.183
        %D。当前经验输入主要改变了移动总量，对换向时机的复现仍有偏差。
      </p>
      <slot name="channels" :macro="macro" />
      <p v-if="study" class="note">
        动作参考由检索得到。单通道消融衡量固定权重对输入的依赖，独立训练的无图模型用于评价总体收益。
      </p>
      <p v-else-if="version === 'v2'">
        按窗口等权，完整输入的频率误差低于任一单通道。停留时长的误差在仅保留路径向量时更低。动作参考本身来自图谱检索，此处测量的是解码器对两路输入的依赖。
      </p>
      <p v-else>
        按窗口等权，两个通道同时关闭后，频率误差从 0.216 Hz 降至 0.171
        Hz。直接引入其他示范的轨迹对本轮解码产生干扰。
      </p>
      <p v-if="!study" class="note">
        回放 {{ d.replay.runs }} 份权重，共
        {{ d.replay.windows }} 个预测窗口。与训练存档的最大坐标差为 {{ d.replay.max_error }}。
      </p>
    </template>
  </section>
</template>
<style scoped>
.retrieval .agent-row {
  display: flex;
  align-items: center;
  gap: 10px 22px;
  flex-wrap: wrap;
  margin: 14px 0;
}
.retrieval .minimum {
  background: #e5f2fc;
  font-weight: 650;
  color: #004977;
}
.retrieval .note {
  color: #415971;
  font-size: 15px;
}
.retrieval td,
.retrieval th {
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.retrieval details {
  background: #f4f8fb;
  padding: 12px 16px;
  margin: 14px 0;
}
.retrieval summary {
  cursor: pointer;
  font-weight: 600;
  color: #045e94;
}
</style>
