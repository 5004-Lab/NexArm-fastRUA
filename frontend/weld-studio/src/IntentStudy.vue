<script setup>
import { shallowRef, ref, computed, watch, onUnmounted } from 'vue'
import {
  loadIntent,
  splits,
  names,
  horizons,
  root,
  orderCases,
  figure,
  gallery,
  phases,
  direction,
} from './intentStudy.js'
import { trackMeasures } from './contextStudy.js'
import { fmt, url, downloadJson, signed } from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import Trajectory3D from './Trajectory3D.vue'

const route = () =>
  Object.hasOwn(splits, location.hash.split('/')[2]) ? location.hash.split('/')[2] : 'test'
const split = ref(route()),
  data = shallowRef(),
  failed = ref(''),
  h = ref(4),
  index = ref(0),
  step = ref(0),
  control = ref('prior'),
  sort = ref('original'),
  view = ref('curves'),
  movie = ref(),
  metric = ref('ade')
const routeChanged = () => {
  split.value = route()
}
window.addEventListener('hashchange', routeChanged)
onUnmounted(() => window.removeEventListener('hashchange', routeChanged))
watch(
  split,
  async (s, _, cleanup) => {
    if (route() !== s && location.hash.startsWith('#results/intent')) {
      history.replaceState(
        history.state,
        '',
        s === 'test' ? '#results/intent' : '#results/intent/' + s,
      )
    }
    let stale = false
    cleanup(() => {
      stale = true
    })
    data.value = null
    failed.value = ''
    index.value = 0
    step.value = 0
    sort.value = 'original'
    try {
      const d = await loadIntent(s)
      if (!stale) data.value = d
    } catch (e) {
      if (!stale) failed.value = e.message
    }
  },
  { immediate: true },
)
const legacy = computed(() => split.value === 'legacy')
const refName = computed(() => (legacy.value ? '光流观测' : '亮区跟踪'))
const study = computed(() => data.value[h.value])
const r = computed(() => data.value.references[index.value])
const path = (key) => study.value.byWindow[key].xy[index.value]
const pred = computed(() => path('intent')),
  other = computed(() => path(control.value))
const base = computed(() => trackMeasures(r.value, other.value))
const m = computed(() => trackMeasures(r.value, pred.value))
const parts = computed(() => study.value.heads.intent)
const block = computed(() => Math.floor(step.value / 4))
const angle = computed(() => direction(r.value, pred.value, h.value, block.value))
const sortList = computed(() => orderCases(data.value, h.value, control.value, sort.value))
const pos = computed(() => sortList.value.findIndex((z) => z.i === index.value))
const page = computed(() => Math.floor(pos.value / 6))
const group = computed(() => sortList.value.slice(page.value * 6, page.value * 6 + 6))
const plots = computed(() =>
  view.value === 'gallery'
    ? gallery(
        data.value,
        group.value.map((z) => z.i),
        h.value,
        control.value,
        refName.value,
      )
    : figure(r.value, pred.value, other.value, control.value, refName.value, h.value),
)
const marker = computed(() => [
  r.value.xy[step.value + 32],
  pred.value[step.value],
  other.value[step.value],
])
const origin = computed(() => 31 + Math.floor(step.value / h.value) * h.value)
const sources = computed(() => new Set(data.value.references.map((z) => z.source)).size)
const ci = computed(() => study.value.comparisons[metric.value])
const separate = [
  ['对比实验', ['intent', 'prior', 'multi', 'trend', 'hold', 'velocity', 'ar', 'local']],
  [
    '消融实验',
    [
      'intent',
      'shuffled',
      'none',
      'noIntent',
      'noTiming',
      'noExtent',
      'noLocal',
      'unguided',
      'raw',
    ],
  ],
]
const errors = {
  ade: '平均位置',
  fde: '终点位置',
  blockEnd: '段末位置',
  legError: '分段位移',
  extent: '段内最大偏移',
  dwell: '停留时长',
  frequency: '摆动频率',
  amplitude: '横向摆幅',
  phaseMismatch: '阶段错判率',
}
const stageRows = computed(() => [
  ['观测', study.value.truth[index.value]],
  ['意图预测', parts.value.pred[index.value]],
  ['曲线判定', study.value.byWindow.intent.phase[index.value]],
  [names[control.value], study.value.byWindow[control.value].phase[index.value]],
])
function move(k) {
  const item = sortList.value[k]
  if (item) index.value = item.i
}
function seek() {
  if (movie.value?.readyState && data.value)
    movie.value.currentTime = r.value.times[step.value + 32]
}
function save() {
  downloadJson(r.value.code + '-intent-' + h.value, {
    sample: r.value,
    horizon: h.value,
    stages: stageRows.value,
    probabilities: parts.value.prob[index.value],
    predictions: Object.fromEntries(Object.keys(study.value.byWindow).map((k) => [k, path(k)])),
  })
}
watch([index, h], () => {
  step.value = 0
})
watch(
  h,
  () => {
    if (data.value && !study.value.stats[control.value]) control.value = 'prior'
  },
  { flush: 'sync' },
)
watch(step, seek)
watch(sort, () => {
  if (data.value) move(0)
})
</script>
<template>
  <nav class="trial-tabs">
    <a href="#results">全部实验</a><a href="#results/stage">6.8　动作阶段预测</a
    ><a href="#results/context">6.9　情境选择</a
    ><a href="#results/intent" aria-current="page">6.10　空间推进预测</a>
    <a href="#results/audit">6.11　轨迹证据评估</a>
  </nav>
  <section class="prose intent-study">
    <h2>6.10　操作意图引导的空间推进预测</h2>
    <div class="agent-row">
      <label
        >观测来源
        <select v-model="split" aria-label="观测来源">
          <option v-for="(v, k) in splits" :value="k" :key="k">{{ v }}</option>
        </select></label
      >
      <label
        >预测设置
        <select v-model.number="h" aria-label="预测设置">
          <option :value="4">每 4 点更新</option>
          <option :value="32">一次预测 32 点</option>
        </select></label
      >
      <a :href="root + split + '.csv'" download>逐窗指标 CSV</a>
      <a :href="root + 'intent.zip'" download>权重及逐种子预测</a>
    </div>
    <p v-if="!data" role="status">{{ failed || '读取轨迹…' }}</p>
    <template v-else>
      <p>
        {{ sources }} 部原片，{{ data.references.length }} 个窗口。{{
          legacy ? '参照为首帧到各帧的光流匹配点。' : '参照为教学视频亮区的时序位置。'
        }}{{
          split === 'test'
            ? '复用原片隔离的既有测试集。'
            : split === 'legacy'
              ? '样本量小，仅用于逐帧复核。'
              : '验证集用于选择权重及阶段解码参数。'
        }}{{
          h === 4 ? '每段起点采用最新观测，独立预测随后四点。' : '只给前 32 点，后半段不接收观测。'
        }}
      </p>
      <h3>轨迹复核</h3>
      <div class="agent-row">
        <label
          >对照
          <select v-model="control" aria-label="轨迹对照">
            <option
              v-for="k in Object.keys(study.stats).filter((x) => x !== 'intent')"
              :key="k"
              :value="k"
            >
              {{ names[k] }}
            </option>
          </select></label
        >
        <select v-model="sort" aria-label="样本排序">
          <option value="original">原片顺序</option>
          <option value="loss">退步最大</option>
          <option value="gain">改善最大</option>
          <option value="error">偏差最大</option>
        </select>
        <button class="textbtn" :disabled="pos === 0" @click="move(pos - 1)">上一窗</button>
        <select v-model.number="index" aria-label="轨迹窗口">
          <option v-for="row in sortList" :key="row.i" :value="row.i">{{ row.code }}</option>
        </select>
        <button class="textbtn" :disabled="pos === sortList.length - 1" @click="move(pos + 1)">
          下一窗
        </button>
        <button class="textbtn" @click="save">导出窗口</button>
      </div>
      <div class="views">
        <button
          v-for="(v, k) in { curves: '逐时偏差', gallery: '多窗对照', space: '时空轨迹' }"
          :aria-pressed="view === k"
          :key="k"
          @click="view = k"
        >
          {{ v }}
        </button>
        <span v-if="view !== 'gallery'"
          >ADE　{{ fmt(m.ade, 5) }}　对照　{{ fmt(base.ade, 5) }}　{{
            m.ade < base.ade ? '降低' : '增加'
          }}
          {{ fmt(Math.abs(m.ade - base.ade), 5) }}</span
        >
        <template v-else
          ><button :disabled="!page" @click="move((page - 1) * 6)">上一页</button>{{ page + 1 }} /
          {{ Math.ceil(sortList.length / 6)
          }}<button :disabled="(page + 1) * 6 >= sortList.length" @click="move((page + 1) * 6)">
            下一页
          </button></template
        >
      </div>
      <Pane
        :title="view === 'gallery' ? '相对位移 · ' + horizons[h] : r.code + '　' + horizons[h]"
        :name="r.code + '-intent-' + h + '-' + control + '-' + view"
        graphic
      >
        <Plate
          v-if="view !== 'space'"
          :key="view"
          :panels="plots"
          :columns="view === 'gallery' ? 3 : 2"
          label="预测轨迹和观测位置"
        />
        <Trajectory3D
          v-else
          :code="r.code"
          :times="r.times"
          :observed="r.xy.slice(0, 32)"
          :target="r.xy.slice(32)"
          :pred="pred"
          :control="other"
          model-name="意图引导"
          :control-name="names[control]"
          :reference-name="refName"
        />
        <template #caption
          >{{
            view === 'space'
              ? '第三轴是时间。相邻预测点按采样顺序连接。'
              : view === 'gallery'
                ? '以第 32 个观测点为原点。各窗独立定标。'
                : '平面轨迹、位置时序及同一时刻的欧氏距离。'
          }}{{
            h === 4
              ? view === 'space'
                ? '段间连线包含观测更新。'
                : '蓝、橙轨迹每四点重新起笔，段间修正不计入预测位移。'
              : '全程使用同一个起点。'
          }}无时间平移或事后配准。</template
        >
      </Pane>
      <h3>{{ r.code }}　阶段判定</h3>
      <div class="study-scroll">
        <table class="research-table states">
          <thead>
            <tr>
              <th>段末 / s</th>
              <th v-for="j in 8" :key="j">{{ fmt(r.times[31 + 4 * j]) }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="[title, seq] in stageRows" :key="title">
              <th>{{ title }}</th>
              <td v-for="(a, j) in seq" :key="j">
                <button :class="['ev' + a, { picked: j === block }]" @click="step = j * 4 + 3">
                  {{ phases[a] }}
                </button>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="inspect" :class="{ optical: legacy }">
        <div v-if="legacy" class="film" :style="{ aspectRatio: r.width + '/' + r.height }">
          <video
            :key="r.code"
            :src="url('video', { id: r.video })"
            muted
            playsinline
            preload="metadata"
            ref="movie"
            @loadedmetadata="seek"
          ></video>
          <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="光流复核原帧">
            <line
              :x1="marker[0][0]"
              :y1="marker[0][1]"
              :x2="marker[1][0]"
              :y2="marker[1][1]"
              stroke="#fff"
              stroke-width="1.4"
              vector-effect="non-scaling-stroke"
            />
            <ellipse
              v-for="(z, i) in marker"
              :key="i"
              :cx="z[0]"
              :cy="z[1]"
              :rx="(11 - i * 2) / r.width"
              :ry="(11 - i * 2) / r.height"
              stroke-width="2.5"
              vector-effect="non-scaling-stroke"
              fill="none"
              :stroke="['#97ff80', '#59c7ff', '#ffb45d'][i]"
            />
          </svg>
        </div>
        <div>
          <div class="agent-row">
            <strong>第 {{ block + 1 }} 段　{{ fmt(r.times[step + 32], 3) }} s</strong>
            <button class="textbtn" @click="step = m.e.indexOf(Math.max(...m.e))">
              定位最大偏差
            </button>
          </div>
          <input type="range" v-model.number="step" min="0" max="31" aria-label="逐点复核" />
          <p>
            观测截至 {{ fmt(r.actual[origin], 3) }} s。当前误差 {{ fmt(m.e[step], 5) }}，对照
            {{ fmt(base.e[step], 5) }}。{{ legacy ? '绿圈为光流，蓝圈为预测，橙圈为对照。' : '' }}
          </p>
          <p>
            段内方向　观测 {{ fmt(angle.x, 1) }}°　预测 {{ fmt(angle.y, 1) }}°　夹角
            {{ fmt(angle.gap, 1) }}°
          </p>
          <p>
            校准前概率　<span v-for="(q, j) in parts.prob[index][block]" :key="j"
              >{{ phases[j] }} {{ fmt(100 * q, 1) }}%　</span
            >
          </p>
        </div>
      </div>
      <h3>空间推进精度</h3>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>意图引导</th>
              <th>ADE ↓</th>
              <th>FDE ↓</th>
              <th>段位移误差 ↓</th>
              <th>方向余弦 ↑</th>
              <th>换向 F1 ↑</th>
              <th>停留 F1 ↑</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="k in [32, 4]" :key="k" :class="{ chosen: h === k }">
              <th>
                <button class="textbtn" @click="h = k">{{ horizons[k] }}</button>
              </th>
              <td v-for="f in ['ade', 'fde', 'legError', 'cos', 'turn', 'pause']" :key="f">
                {{ fmt(data[k].stats.intent[f], f === 'ade' || f === 'fde' ? 5 : 4) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        位置按画面宽高归一化。方向在像素平面计算，每四点比较一次净位移，零位移记为
        0。以下表格均采用{{ horizons[h] }}。
      </p>
      <div v-for="[title, keys] in separate" :key="title">
        <h3>{{ title }}</h3>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>方法</th>
                <th>ADE ↓</th>
                <th>FDE ↓</th>
                <th>范围比</th>
                <th>方向 ↑</th>
                <th>换向 F1 ↑</th>
                <th>停留 F1 ↑</th>
                <th>摆幅 / %D ↓</th>
                <th>频率 / Hz ↓</th>
                <th>停留 / s ↓</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="k in keys.filter((a) => study.stats[a])"
                :key="k"
                :class="{ chosen: k === 'intent' }"
              >
                <th>{{ names[k] }}</th>
                <td
                  v-for="f in [
                    'ade',
                    'fde',
                    'reach',
                    'cos',
                    'turn',
                    'pause',
                    'amplitude',
                    'frequency',
                    'dwell',
                  ]"
                  :key="f"
                >
                  {{ fmt(study.stats[k][f], ['ade', 'fde'].includes(f) ? 5 : 3) }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <p>
        范围比为最大偏移之比，理想值为 1。摆幅按画面对角线 D 归一化。末三列为绝对误差。{{
          h === 4 ? '范围比及末三列基于拼接序列，包含观测校正。方向和事件只统计段内预测。' : ''
        }}
      </p>
      <h3>阶段混淆</h3>
      <p v-if="split === 'test'">
        {{
          h === 4
            ? '解码后换向命中 47 / 149，停留命中 142 / 167。误停集中在推进阶段。去掉阶段执行，位置误差降至 0.01858，换向 F1 从 0.336 降至 0.166。'
            : '模型预测的移动范围平均为观测的 63.5%，行程仅为 47.0%。关掉跨原片检索后，平均位置误差从 0.04434 变为 0.04439。按原片配对的区间跨零，长程收益尚不确定。'
        }}
      </p>
      <p v-if="legacy">
        {{
          h === 4
            ? '七个窗口中两个优于上版情境策略。03-0880-001 末段向左上移动，横向观测位移为 −0.073 W，预测为 +0.004 W。'
            : '07-0246-006 的观测终点向右移动 0.071 W，预测终点向左移动 0.002 W。七窗平均位置误差为 0.04399，上版推进趋势为 0.04106。'
        }}
      </p>
      <div class="matrices">
        <table
          class="research-table"
          v-for="[title, c] of [
            ['意图预测', parts.table],
            ['生成轨迹', study.stats.intent.table],
          ]"
          :key="title"
        >
          <caption>
            {{
              title
            }}
          </caption>
          <thead>
            <tr>
              <th>观测</th>
              <th v-for="p in phases" :key="p">{{ p }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, i) in c" :key="i">
              <th>{{ phases[i] }}</th>
              <td
                v-for="(n, j) in row"
                :key="j"
                :style="{
                  background:
                    'rgba(0,114,189,' +
                    (0.03 +
                      (0.33 * n) /
                        Math.max(
                          1,
                          row.reduce((a, b) => a + b, 0),
                        )) +
                    ')',
                }"
              >
                {{ n }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        行表示观测类别，列表示模型类别。每段独立计数。{{ study.stats.intent.table[1][1] }} 段换向和
        {{ study.stats.intent.table[2][2] }} 段停留在对应时段得到复现。另有
        {{ study.stats.intent.table[0][2] }} 段推进在生成轨迹中被判为停留。
      </p>
      <h3>原片级配对差值</h3>
      <div class="agent-row">
        <label
          >误差指标
          <select v-model="metric">
            <option v-for="(v, k) in errors" :value="k" :key="k">{{ v }}</option>
          </select></label
        >正值表示意图引导的误差更低
      </div>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>对照</th>
              <th>平均差值</th>
              <th>95% 区间</th>
              <th>改善原片</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(item, k) in ci" :key="k">
              <th>{{ names[k] }}</th>
              <td>{{ signed(item.delta, 6) }}</td>
              <td>[{{ signed(item.lo, 6) }}, {{ signed(item.hi, 6) }}]</td>
              <td>{{ item.wins }} / {{ item.n }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        先合并同一原片的窗口，再按原片重采样 5,000 次。{{
          legacy ? '仅 3 部原片，区间只描述本组波动。' : '区间未做多重比较校正。'
        }}表中主指标按窗口平均，原片级差值另行计算。
      </p>
      <details>
        <summary>训练设置及评价口径</summary>
        <p>
          {{ data.setup.gpu }}。{{ data.setup.sources }} 部训练原片，{{ data.setup.training }}
          个训练窗口。冻结视觉特征，按近期运动、阶段和图像相似度检索其他训练原片的 24
          个候选。对每段预测方向及阶段，再重排候选并生成位移。整段模型一次输出八段，分段模型每次输出一段。
        </p>
        <p>
          每个模型使用相同的五个种子训练。展示五次预测的均值经阶段解码后的轨迹。时序错配组将同窗示范的后续动作循环错开，无图谱组关闭跨原片检索，各组均保留片内记忆。去意图组关闭方向和阶段，去时机组只保留方向。去阶段执行组保留连续位移校正。
        </p>
        <p>
          低速界限取前段速度中位数的 48%，最低为每秒 0.0001
          D。四步内连续两个低速间隔判为停留。前后段均有效移动且方向夹角超过 90°
          判为换向。其余归入推进。标签来自二维位置，无法直接确认操作者的主观意图。
        </p>
        <p>
          验证集确定网络和历史自回归的位移系数
          {{ study.spec.scale.join('、') }}。模型输出校正后乘以
          {{ study.spec.local[0] }}，再叠加权重为
          {{ study.spec.local[1] }}
          的片内位移。片内检索比较最近四步和已完成的历史四步，按距离加权估计随后四步的位移，长程预测不重复累加。阶段判别在换向、停留的对数概率上分别加
          {{ study.spec.bias.join('、') }}。按验证集宏平均 F1 选择阶段执行强度
          {{ study.spec.gain }}，要求验证集平均及段末位置误差增幅均不超过 3%。
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <thead>
              <tr>
                <th>单次训练 ADE</th>
                <th v-for="seed in data.setup.seeds" :key="seed">{{ seed }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(v, k) in study.seedMetrics" :key="k">
                <th>{{ names[k] }}</th>
                <td v-for="(a, i) in v.ade" :key="i">{{ fmt(a, 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </template>
  </section>
</template>
<style scoped>
.intent-study .agent-row,
.views {
  display: flex;
  gap: 10px 16px;
  align-items: center;
  flex-wrap: wrap;
  margin: 12px 0;
  font:
    15px/1.65 system-ui,
    sans-serif;
}
.views button,
.states button {
  cursor: pointer;
  font: inherit;
  background: #edf3f8;
  color: #12385b;
  border: none;
  padding: 5px 10px;
}
.views button[aria-pressed='true'] {
  color: white;
  background: #0067a9;
}
.views span {
  margin-left: auto;
  font-variant-numeric: tabular-nums;
}
.intent-study button:disabled {
  opacity: 0.4;
  cursor: default;
}
.intent-study .research-table {
  font-variant-numeric: tabular-nums;
  width: 100%;
}
.intent-study .research-table :is(td, th) {
  padding: 7px 9px;
  white-space: nowrap;
  text-align: right;
}
.intent-study .research-table th:first-child {
  text-align: left;
}
.intent-study .states td {
  padding: 2px;
}
.states button {
  width: 100%;
  padding: 5px;
}
.states button.ev1 {
  color: #823300;
  background: #ffe2c4;
}
.states button.ev2 {
  color: #4b287a;
  background: #e5dff2;
}
.states button.picked {
  box-shadow: inset 0 0 0 2px #0067a9;
}
.chosen {
  background: #e4f2fb;
}
.inspect {
  display: grid;
  grid-template-columns: minmax(0, 1fr);
  gap: 22px;
  align-items: center;
}
.optical {
  grid-template-columns: minmax(210px, 38%) 1fr;
}
.film {
  position: relative;
  width: 100%;
}
.film video,
.film svg {
  position: absolute;
  inset: 0;
  height: 100%;
  width: 100%;
}
.inspect input {
  width: 100%;
  accent-color: #0072bd;
}
.intent-study .inspect p {
  margin: 0.3em 0;
  text-indent: 0;
}
.matrices {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
}
.intent-study summary {
  cursor: pointer;
  color: #00588f;
}
@media (max-width: 800px) {
  .optical,
  .matrices {
    grid-template-columns: 1fr;
  }
  .views span {
    margin-left: 0;
  }
}
</style>
