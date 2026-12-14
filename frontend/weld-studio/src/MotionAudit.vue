<script setup>
import { computed, ref, shallowRef, watch, onUnmounted } from 'vue'
import { labels, sets, curves, auditPlots, grouped, summary, root } from './motionAudit.js'
import { splits, phases, loadIntent, orderCases } from './intentStudy.js'
import { fmt, signed, url } from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
const route = () =>
  Object.hasOwn(splits, location.hash.split('/')[2]) ? location.hash.split('/')[2] : 'test'
const split = ref(route()),
  h = ref(4),
  control = ref('patch'),
  index = ref(0),
  step = ref(32),
  sort = ref('original'),
  data = shallowRef(),
  err = ref(''),
  movie = ref()
const update = () => {
  split.value = route()
}
window.addEventListener('hashchange', update)
onUnmounted(() => window.removeEventListener('hashchange', update))
watch(
  split,
  async (s, _, cleanup) => {
    let stale = false
    cleanup(() => {
      stale = true
    })
    data.value = null
    err.value = ''
    index.value = 0
    step.value = 32
    sort.value = 'original'
    if (route() !== s && location.hash.startsWith('#results/audit'))
      history.replaceState(
        history.state,
        '',
        s === 'test' ? '#results/audit' : '#results/audit/' + s,
      )
    try {
      const packet = await loadIntent(s, root)
      if (!stale) data.value = packet
    } catch (e) {
      if (!stale) err.value = e.message
    }
  },
  { immediate: true },
)
const d = computed(() => data.value[h.value])
const legacy = computed(() => split.value === 'legacy')
const a = computed(() => data.value.audit[index.value])
const audit = computed(() => summary(data.value.audit))
const r = computed(() => data.value.references[index.value])
const list = computed(() => orderCases(data.value, h.value, control.value, sort.value, 'adaptive'))
const current = computed(() => list.value.find((o) => o.i === index.value))
const sourceCount = computed(() => new Set(data.value.references.map((v) => v.source)).size)
const charts = computed(() =>
  curves(
    r.value,
    d.value,
    index.value,
    control.value,
    legacy.value ? '光流点' : '亮区跟踪',
    h.value,
  ),
)
const markers = computed(() => [
  r.value.xy[step.value],
  ...(step.value >= 32
    ? ['adaptive', control.value].map((k) => d.value.byWindow[k].xy[index.value][step.value - 32])
    : []),
])
const inspect = computed(() => d.value.comparisons.ade[control.value])
const methods = computed(() => [...sets[0][1].slice(1), ...sets[1][1].slice(1)])
const groups = computed(() => grouped(data.value.references, d.value))
const stats = computed(() => d.value.stats.adaptive)
const status = computed(() => [
  d.value.counts,
  stats.value.counts,
  d.value.stats[control.value].counts,
])
function seek() {
  if (movie.value?.readyState && data.value) movie.value.currentTime = r.value.times[step.value]
}
watch(step, seek)
watch(index, () => {
  step.value = 32
})
watch(sort, () => {
  if (data.value) index.value = list.value[0].i
})
function focusError() {
  const e = d.value.byWindow.adaptive.xy[index.value].map(([x, y], i) =>
    Math.hypot(x - r.value.xy[32 + i][0], y - r.value.xy[32 + i][1]),
  )
  step.value = 32 + e.indexOf(Math.max(...e))
}
</script>
<template>
  <nav class="trial-tabs">
    <a href="#results">全部实验</a><a href="#results/intent">6.10　空间推进预测</a
    ><a href="#results/audit" aria-current="page">6.11　轨迹证据评估</a>
  </nav>
  <section class="prose motion-audit">
    <h2>6.11　操作轨迹的跨方法评估</h2>
    <div class="agent-row">
      <label
        >数据
        <select v-model="split" aria-label="评估数据">
          <option v-for="(v, k) in splits" :key="k" :value="k">{{ v }}</option>
        </select></label
      >
      <label
        >时域
        <select v-model.number="h" aria-label="评估时域">
          <option :value="4">每 4 点更新</option>
          <option :value="32">一次预测 32 点</option>
        </select></label
      >
      <a :href="root + split + '.csv'" download>逐窗数据 CSV</a>
      <a :href="root + 'motion.zip'" download>训练记录及预测 ZIP</a>
      <a href="#trajectory/evidence">复核工具端部</a>
      <a v-if="!legacy" href="#results/audit/legacy">核对光流原帧</a
      ><a v-else href="#results/audit">教学测试集</a>
    </div>
    <p v-if="!data" role="status">{{ err || '读取同窗对比数据…' }}</p>
    <template v-else>
      <p>
        {{ sourceCount }} 部原片，{{ data.references.length }} 个窗口。{{
          legacy
            ? '光流跟踪的初始点为电弧发光中心，光照、遮挡及视角变化都可能引起偏移。'
            : '教学集跟踪图像亮区，位置按画面宽高归一化。'
        }}{{
          split === 'test'
            ? '沿用既有测试原片，本次是复验。'
            : split === 'validation'
              ? '用于选择预测先验及解码参数。'
              : '仅用于复核，未参与参数选择。'
        }}所有窗口均保留。
      </p>
      <h3>同窗预测精度</h3>
      <p v-if="split === 'test'">
        {{
          h === 4
            ? 'PatchTST 的位置误差最低。段内校正减少了停留时间误差，但位置误差略有增加。'
            : 'Chronos-2 和校正模型的平均位置误差接近。整段校正的换向命中率仍低于上版意图模型。'
        }}
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>方法</th>
              <th>ADE ↓</th>
              <th>FDE ↓</th>
              <th>宏 F1 ↑</th>
              <th>换向 F1 ↑</th>
              <th>停留 F1 ↑</th>
              <th>停留误差 / s ↓</th>
              <th>方向余弦 ↑</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="k in sets[0][1]"
              :key="k"
              :class="{ mainrow: k === 'adaptive', selected: k === control }"
            >
              <th>
                <button v-if="k !== 'adaptive'" class="textbtn" @click="control = k">
                  {{ labels[k] }}</button
                ><span v-else>{{ labels[k] }}</span>
              </th>
              <td v-for="f in ['ade', 'fde', 'macro', 'turn', 'pause', 'dwell', 'cos']" :key="f">
                {{ fmt(d.stats[k][f], ['ade', 'fde'].includes(f) ? 5 : 3) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        ADE 衡量同一时刻的平均距离，FDE 衡量末点距离，越低越好。动作 F1 要求在同一四步区间内命中。{{
          h === 4
            ? '分段位置每四点更新，停留总时长包含观测校正，事件只按段内位移判定。'
            : '只给前 32 点，后半段不使用新观测。'
        }}
      </p>
      <h3>阶段偏差来源</h3>
      <div class="twocol">
        <table class="research-table">
          <caption>
            阶段计数
          </caption>
          <thead>
            <tr>
              <th>来源</th>
              <th v-for="v in phases" :key="v">{{ v }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, j) in status" :key="j">
              <th>{{ ['观测', labels.adaptive, labels[control]][j] }}</th>
              <td v-for="(n, k) in row" :key="k">{{ n }}</td>
            </tr>
          </tbody>
        </table>
        <table class="research-table">
          <caption>
            校正轨迹的混淆矩阵
          </caption>
          <thead>
            <tr>
              <th>观测</th>
              <th v-for="v in phases" :key="v">{{ v }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, j) in stats.table" :key="j">
              <th>{{ phases[j] }}</th>
              <td
                v-for="(n, k) in row"
                :key="k"
                :style="{
                  background:
                    'rgba(0,114,189,' + (0.03 + (0.35 * n) / Math.max(1, d.counts[j])) + ')',
                }"
              >
                {{ n }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        观测中 {{ d.counts[1] }} 段换向，生成轨迹命中 {{ stats.table[1][1] }} 段，误报
        {{ stats.counts[1] - stats.table[1][1] }} 段。观测为推进的区间中，{{ stats.table[0][2] }}
        段在预测中变成停留。方向相反的续段经平均后位移可能缩小，连续两步低速便会触发停留标签。
      </p>
      <div v-if="!legacy" class="study-scroll">
        <table class="research-table">
          <caption>
            原始时间戳敏感性
          </caption>
          <thead>
            <tr>
              <th>四步区间</th>
              <th>段数</th>
              <th>观测停留</th>
              <th>生成停留</th>
              <th>停留 F1</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(v, k) of groups" :key="k">
              <th>{{ k ? '含重复采样' : '时间戳递增' }}</th>
              <td>{{ v.n }}</td>
              <td>{{ v.actual }}</td>
              <td>{{ v.pred }}</td>
              <td>{{ fmt(v.f1, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <h3>轨迹形态复核</h3>
      <div class="agent-row">
        <label
          >对照
          <select v-model="control" aria-label="评估对照">
            <option v-for="k of methods" :value="k" :key="k">{{ labels[k] }}</option>
          </select></label
        >
        <select v-model="sort" aria-label="复核顺序">
          <option value="original">原片顺序</option>
          <option value="loss">退步最大</option>
          <option value="gain">改善最大</option>
          <option value="error">偏差最大</option>
        </select>
        <select aria-label="复核窗口" v-model.number="index">
          <option v-for="z of list" :key="z.i" :value="z.i">{{ z.code }}</option>
        </select>
        <span>ADE　{{ fmt(current.e, 5) }}　对照　{{ fmt(current.e + current.gain, 5) }}</span>
      </div>
      <template v-if="legacy">
        <div class="twocol inspect">
          <div
            class="film"
            :style="{
              aspectRatio: r.width + '/' + r.height,
              maxWidth: (490 * r.width) / r.height + 'px',
            }"
          >
            <video
              :key="r.code"
              :src="url('video', { id: r.video })"
              muted
              playsinline
              preload="metadata"
              ref="movie"
              @loadedmetadata="seek"
            ></video>
            <svg viewBox="0 0 1 1" preserveAspectRatio="none" aria-label="逐帧光流定位">
              <ellipse
                v-for="(z, i) in markers"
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
            <strong>{{ r.code }}　{{ fmt(r.times[step], 3) }} s</strong>
            <input aria-label="光流采样点" type="range" min="0" max="63" v-model.number="step" />
            <div class="agent-row">
              <button class="textbtn" @click="step = a.back.indexOf(Math.max(...a.back))">
                最大往返残差</button
              ><button class="textbtn" @click="focusError">最大预测偏差</button>
            </div>
            <p>绿色为光流点，蓝色为校正预测，橙色为对照。前半段仅显示观测。</p>
            <table class="research-table">
              <tbody>
                <tr>
                  <th>首帧目标</th>
                  <td>{{ a.target }}</td>
                </tr>
                <tr>
                  <th>往返残差</th>
                  <td>{{ fmt(a.back[step]) }} px</td>
                </tr>
                <tr>
                  <th>起点敏感度</th>
                  <td>{{ fmt(a.sensitivity[step]) }} px</td>
                </tr>
                <tr>
                  <th>邻域过亮比例</th>
                  <td>{{ fmt(a.saturation[step] * 100, 1) }}%</td>
                </tr>
                <tr>
                  <th>背景位移</th>
                  <td>{{ a.camera[step] == null ? '证据不足' : fmt(a.camera[step]) + ' px' }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
        <Pane title="首帧对应关系的稳定性" :name="'flow-' + r.code" graphic
          ><Plate :panels="auditPlots(r, a)" :columns="2" :legend="false" /><template #caption
            >首帧跟踪至当前帧，再反向跟踪，计算回到首帧时的偏差。起点在四个方向各移动 3
            px，比较位移变化最大值。坐标按 {{ r.width }} × {{ r.height }} 解码画面计算。</template
          ></Pane
        >
      </template>
      <Pane
        :title="r.code + '　同一时间轴上的位置偏差'"
        :name="'motion-' + r.code + '-' + h + '-' + control"
        graphic
        ><Plate :panels="charts" :columns="2" label="同窗观测与模型预测" /><template #caption
          >黑色为{{ legacy ? '光流对应点' : '亮区跟踪位置' }}。{{
            h === 4 ? '每段从最新观测位置重新起笔。' : '预测仅从前段终点起笔。'
          }}未对预测做时间平移或空间配准。</template
        ></Pane
      >
      <template v-if="legacy">
        <h3>光流可信度分层</h3>
        <p>
          跟踪到的发光区域会随曝光和电弧形态改变。核验工具轨迹需要独立标记工具上的固定点，借助工件上的定位标记消除视角变化，再对照同步采集的位置记录。缺少这类参照时，仅报告图像运动。
        </p>
        <p>
          {{ audit.total }} 次跨帧对应的往返残差中位数为 {{ fmt(audit.median) }} px，最大
          {{ fmt(audit.worst) }} px。{{ audit.over }} 次超过 10 px。仅
          {{ audit.camera }}
          次有足够的背景匹配点来估计镜头位移。低往返偏差也不能证明跟踪点始终位于同一物理部位。
        </p>
        <div class="study-scroll">
          <table class="research-table">
            <caption>
              后半段预测点的分层误差
            </caption>
            <thead>
              <tr>
                <th>往返残差 / px</th>
                <th>观测点数</th>
                <th>校正 ADE</th>
                <th>{{ labels[control] }} ADE</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="item in d.reliability" :key="item.lo">
                <th>
                  {{ item.hi == null ? '≥ ' + item.lo : '[' + item.lo + ', ' + item.hi + ')' }}
                </th>
                <td>{{ item.count }}</td>
                <td>{{ fmt(item.adaptive, 5) }}</td>
                <td>{{ fmt(item[control], 5) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <p>
          过亮比例统计跟踪点周围 11 × 11 邻域中灰度不低于 245
          的像素。往返残差和过亮比例只供诊断，未参与训练或筛除样本。
        </p>
      </template>
      <h3>组件消融</h3>
      <p>
        验证集按位置误差选出
        {{ labels[d.settings.choice] }} 作为当前时域的预测先验。上版意图模型的位移占比为
        {{ fmt(100 * d.settings.beta, 1) }}%，片内变化系数为 {{ fmt(d.settings.gain, 1) }}。{{
          d.settings.beta === 0
            ? '该时域只用意图模型判断是否在停留段抑制局部变化。'
            : '融合两条预测后，按动作阶段恢复段内变化。'
        }}校正不改变各四步段的终点。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>方法</th>
              <th>ADE ↓</th>
              <th>宏 F1 ↑</th>
              <th>停留误差 / s ↓</th>
              <th>摆幅误差 / %D ↓</th>
              <th>频率误差 / Hz ↓</th>
            </tr>
          </thead>
          <tbody>
            <tr
              v-for="k in sets[1][1]"
              :key="k"
              :class="{ mainrow: k === 'adaptive', selected: k === control }"
            >
              <th>
                <button v-if="k !== 'adaptive'" class="textbtn" @click="control = k">
                  {{ labels[k] }}</button
                ><span v-else>{{ labels[k] }}</span>
              </th>
              <td v-for="f in ['ade', 'macro', 'dwell', 'amplitude', 'frequency']" :key="f">
                {{ fmt(d.stats[k][f], f === 'ade' ? 5 : 3) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        按原片配对，{{ labels[control] }} 的 ADE 减去校正模型的 ADE 为
        {{ signed(inspect.delta, 6) }}，95% 区间 [{{ signed(inspect.lo, 6) }},
        {{ signed(inspect.hi, 6) }}]。{{ inspect.wins }} / {{ inspect.n }} 部原片误差下降。{{
          legacy
            ? '原片数量很少，区间仅作描述。'
            : '主表按窗口等权，区间按原片等权重采样 5,000 次。'
        }}
      </p>
      <details>
        <summary>复现方法及文献</summary>
        <p>
          所有方法使用相同采样点。经典对照为末点保持、匀速外推和恒速卡尔曼滤波。滤波在 32
          个既有采样点上初始化，过程噪声和测量噪声方差比由验证集选定。学习对照用最近 32
          个二维坐标。历史意图模型另有冻结视觉特征和示范库。
        </p>
        <p>
          <a href="https://arxiv.org/abs/2205.13504">DLinear</a> 采用 25 点滑动均值分解。<a
            href="https://arxiv.org/abs/2211.14730"
            >PatchTST</a
          >
          采用双层通道独立编码器，块长 8、步长 4。两者按短序列适配，在
          {{ data.setup.training }} 个训练窗口上各用五个种子重训，报告集成轨迹。<a
            href="https://arxiv.org/abs/2510.15821"
            >Chronos-2</a
          >
          使用<a href="https://huggingface.co/amazon/chronos-2">官方预训练权重</a
          >零样本预测，取二维边际中位数，关闭跨样本学习。公开时序基准的排名不能直接外推到操作视频。
        </p>
        <p>
          从已观测片段检索历史速度和净位移相似的四步动作，移除端点连线后叠加局部变化。验证集将平均和段末位置误差分别限定在各自最小值的
          103% 内，再取阶段宏 F1 最高的组合。无图谱及错配组复用上一轮独立训练的分支。替换先验组采用
          {{ d.settings.choice === 'patch' ? 'Chronos-2' : 'PatchTST' }} 重新校准。摆幅按画面对角线
          D 归一化。
        </p>
        <p>
          <a href="https://arxiv.org/abs/2003.12039">RAFT</a>
          估计图像对应关系。物理点的轨迹评估还需独立的位置和可见性证据，可参考
          <a href="https://arxiv.org/abs/2211.03726">TAP-Vid</a
          >。当前数据不能提供三维位姿或实际加工质量。
        </p>
      </details>
    </template>
  </section>
</template>
<style scoped>
.motion-audit .agent-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px 18px;
  font:
    15px/1.5 system-ui,
    sans-serif;
  margin: 14px 0;
}
.motion-audit .research-table {
  width: 100%;
  font-variant-numeric: tabular-nums;
}
.motion-audit .research-table :is(th, td) {
  padding: 8px 10px;
  text-align: right;
  white-space: nowrap;
}
.motion-audit .research-table th:first-child {
  text-align: left;
}
.motion-audit .research-table button {
  padding: 0;
  font: inherit;
}
.motion-audit .mainrow {
  background: #e3f2fd;
  font-weight: 650;
}
.motion-audit .selected {
  background: #fff2e3;
}
.motion-audit .twocol {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 24px;
  align-items: center;
}
.motion-audit .inspect strong {
  display: inline-block;
  text-align: left;
}
.motion-audit .film {
  position: relative;
  width: 100%;
  max-height: 490px;
  max-width: 100%;
  justify-self: center;
}
.film video,
.film svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: fill;
}
.inspect input {
  width: 100%;
  accent-color: #0072bd;
}
.motion-audit .inspect p {
  text-indent: 0;
}
.motion-audit details summary {
  cursor: pointer;
  color: #0067a0;
}
@media (max-width: 820px) {
  .motion-audit .twocol {
    grid-template-columns: 1fr;
    overflow: auto;
  }
}
</style>
