<script setup>
import { computed, ref } from 'vue'
import { arms, metrics, summarise } from './retrieval.js'
import { stageNames, stageStats } from './stageStats.js'
import { fmt } from './research.js'
import Pane from './Pane.vue'
import MatrixPlot from './MatrixPlot.vue'
const props = defineProps({ study: Object, macro: Boolean })
const stats = computed(() => stageStats(props.study, props.macro))
const summary = computed(() =>
  Object.fromEntries(
    ['previous', 'raw', 'noState', 'metrics'].map((k) => [
      k,
      summarise(props.study, props.macro, k).real,
    ]),
  ),
)
const labels = { ...arms, noState: '关闭阶段输入重训' }
const correction = computed(() => props.study.balance?.[props.macro ? 'source' : 'window'])
const view = ref(0)
const kind = ref('trajectory')
const chart = computed(() => {
  const r = stats.value.rows[view.value]
  const matrix =
    kind.value === 'corrected'
      ? correction.value[r.arm].after.headConfusion
      : kind.value === 'trajectory'
        ? r.matrix
        : r.head.matrix
  return {
    x: stageNames,
    y: stageNames,
    values: matrix.map((row) =>
      row.map(
        (v) =>
          (100 * v) /
          Math.max(
            1e-8,
            row.reduce((a, b) => a + b, 0),
          ),
      ),
    ),
  }
})
</script>
<template>
  <p v-if="macro && study.partition === 'test'">
    <strong>本轮发现　</strong>真实图谱组的停留时长误差比上轮下降 35.54%，66 部原片中有 51
    部改善。无图组也从 0.479 降至 0.346 s。两组本轮只差 0.00031 s，五个种子中真实图谱仅两次更好。
  </p>
  <h2>停留时长的预测误差</h2>
  <p>
    阶段预测器估计未来 32
    步中的低速时间占比。下表将预测占比换算为秒，再从生成位移独立计算实际低速时长。上轮采用相同原片、种子及图谱条件。
  </p>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>训练条件</th>
          <th>上轮误差 / s</th>
          <th>占比换算误差 / s</th>
          <th>本轮轨迹误差 / s</th>
          <th>上轮低速错时率</th>
          <th>本轮低速错时率</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in stats.rows" :key="r.arm">
          <th>{{ r.label }}</th>
          <td>{{ fmt(r.previous, 4) }}</td>
          <td>{{ fmt(r.headError, 4) }}</td>
          <td>{{ fmt(r.dwell, 4) }}</td>
          <td>{{ fmt(100 * r.oldMismatch, 2) }}%</td>
          <td>{{ fmt(100 * r.mismatch, 2) }}%</td>
        </tr>
      </tbody>
    </table>
  </div>
  <p>
    固定基线取全部训练窗口低速时长占比的中位数
    {{ fmt(100 * study.trainMedian, 2) }}%，按各窗口时长折算后绝对误差为
    {{ fmt(stats.constant, 4) }} s。这一基线只预测累计时长。
  </p>
  <p v-if="macro && study.partition === 'test'">
    与中位数基线相比，完整模型误差只少 0.0077 s，原片配对差的 95% 区间为 [−0.0087, 0.0233] s。15
    个间歇停留窗口的示范平均停留 1.280 s，预测为 0.588 s。长停仍被明显低估。
  </p>
  <h2>动作阶段的时间定位</h2>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>训练条件</th>
          <th>阶段预测宏 F1</th>
          <th>轨迹宏 F1</th>
          <th v-for="name in stageNames">{{ name }} F1</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="r in stats.rows" :key="r.arm">
          <th>{{ r.label }}</th>
          <td>{{ fmt(r.head.macro, 3) }}</td>
          <td>{{ fmt(r.macro, 3) }}</td>
          <td v-for="v in r.f1">{{ fmt(v, 3) }}</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div class="row">
    <label
      >对照组　<select v-model="view">
        <option v-for="(r, i) in stats.rows" :value="i">{{ r.label }}</option>
      </select></label
    >
    <label
      >阶段来源　<select v-model="kind">
        <option value="trajectory">生成轨迹</option>
        <option value="head">阶段概率最大项</option>
        <option v-if="correction" value="corrected">先验校正后的阶段概率最大项</option>
      </select></label
    >
  </div>
  <Pane
    title="动作阶段混淆矩阵"
    :name="'stage-confusion-' + study.partition + '-' + view + '-' + kind"
    graphic
  >
    <MatrixPlot :chart="chart" :decimals="1" label="按示范类别归一化 / %" />
    <template #caption
      >Fig.
      6.8h　行表示示范，列表示预测。每窗按时长统计，再合并种子及样本。阶段标签由二维轨迹计算。低速间隔记为停留，其余间隔内方向改变超过
      60° 记为换向，其他移动归入推进。F1 从归一化行之前的联合分布计算。</template
    >
  </Pane>
  <details v-if="correction" open>
    <summary>补充分析　训练类别先验校正</summary>
    <p>
      主实验中，阶段概率最大项始终为推进。调速器仍可按相对概率分配低速步。为检查类别不均衡的影响，将三类得分分别减去训练集类别频率的自然对数，再以原权重重放所有窗口。训练步数依次为
      {{ study.balance.counts.join('、') }}。此项为事后分析，主实验数值保留。
    </p>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>条件</th>
            <th>阶段宏 F1</th>
            <th>轨迹宏 F1</th>
            <th>停留误差 / s</th>
            <th>低速错时率</th>
            <th>ADE</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(r, arm) in correction" :key="arm">
            <th>{{ labels[arm] }}</th>
            <td
              v-for="k in ['headConfusionF1', 'confusionF1', 'dwell', 'slowMismatch', 'ade']"
              :key="k"
            >
              {{ fmt(r.before[k], k === 'ade' ? 5 : 4) }} /
              {{ fmt(r.after[k], k === 'ade' ? 5 : 4) }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      各列依次为校正前 / 校正后。宏 F1
      越高越好，误差及错时率越低越好。矩阵支持切换至校正后的阶段概率。
    </p>
    <p v-if="macro && study.partition === 'test'">
      校正后，完整模型的阶段宏 F1 从 0.272 升至 0.316，生成轨迹宏 F1 从 0.340 微降至
      0.339。修正类别偏好改善了阶段分类，生成动作的时序仍未相应改善。
    </p>
  </details>
  <h2>图谱状态输入的独立贡献</h2>
  <div class="study-scroll">
    <table class="research-table">
      <thead>
        <tr>
          <th>误差 ↓</th>
          <th>上轮相位模型</th>
          <th>调速前轨迹</th>
          <th>关闭图谱阶段输入重训</th>
          <th>完整模型</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="([title, n], key) in metrics">
          <th>{{ title }}</th>
          <td v-for="name in ['previous', 'raw', 'noState', 'metrics']">
            {{ fmt(summary[name][key].avg, n + 1) }}
          </td>
        </tr>
      </tbody>
    </table>
  </div>
  <p>
    调速前轨迹取自同一模型的位移解码分支。关闭图谱阶段输入组保留三条检索路径及动作参考，使用相同的监督标签和训练目标，独立重训五次。
  </p>
</template>
