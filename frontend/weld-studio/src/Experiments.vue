<script setup>
import { ref, computed, watch } from 'vue'
import {
  studio,
  fmt,
  inks,
  useRecord,
  loadModel,
  legend,
  method,
  label,
  axisScale,
  names,
  downloadJson,
  select,
  sample,
} from './research.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import { series, units, channelTitles } from './paper.js'
const props = defineProps({ title: String, page: String })
const compare = props.page === 'comparison'
const ctx = () => (studio.policy ? { model: studio.model, policy: studio.policy } : null)
const { data: d, error } = useRecord('experiments', () =>
  studio.policy ? { ...ctx(), profiles: compare ? 0 : 1 } : null,
)
const held = computed(() => studio.overview.samples.filter((v) => v.split === 'test'))
const id = ref(sample.value.split === 'test' ? studio.selected : held.value[1].id)
const { data: t, error: trialError } = useRecord('trial', () =>
  !compare && studio.policy ? { ...ctx(), id: id.value } : null,
)
const channel = ref(-1)
const labels = {
  target: '示范',
  standalone: '独立轨迹头',
  reference: 'Fast-RUA 参考',
  baseline: '无补偿',
  corrected: '残差补偿',
}
const keys = ['baseline', 'target', 'standalone', 'reference', 'corrected']
const order = ['standalone', 'reference', 'baseline', 'corrected']
const byType = { target: 0, standalone: 3, reference: 1, baseline: 4, corrected: 2 }
// Build plates from actual paired hold-out IDs, never from a ranking by error.
const gridIndex = ref(0)
const showDelta = ref(false)
const grids = computed(() => {
  if (!d.value || compare) return []
  const pages = []
  for (const operator of d.value.operators) {
    const rows = d.value.samples.filter((r) => r.operator === operator && r.xy)
    const groups = [...new Set(rows.map((r) => r.geometry))].map((g) =>
      rows
        .filter((r) => r.geometry === g && r.side === 'A')
        .sort((a, b) => a.pair.localeCompare(b.pair)),
    )
    for (let repeat = 0; repeat < Math.max(0, ...groups.map((g) => g.length)); repeat++) {
      const items = groups.map((g) => g[repeat]).filter(Boolean)
      for (let i = 0; i < items.length; i += 3) {
        const a = items.slice(i, i + 3)
        const b = a.map((r) => rows.find((s) => s.pair === r.pair && s.side === 'B'))
        if (b.every(Boolean)) pages.push({ operator, repeat: repeat + 1, rows: [...a, ...b] })
      }
    }
  }
  return pages
})
watch(
  grids,
  (pages) => {
    const found = pages.findIndex((p) => p.rows.some((r) => r.id === id.value))
    gridIndex.value = found < 0 ? 0 : found
  },
  { immediate: true },
)
const currentGrid = computed(() => grids.value[gridIndex.value])
const profiles = computed(() => {
  const panels = currentGrid.value.rows.map((r) => ({
    title: (studio.overview.geometry[r.geometry] || r.geometry) + ' · ' + r.side,
    xlabel: showDelta.value ? 'Relative time / %' : 'Longitudinal / L',
    ylabel: showDelta.value ? 'Δd / mm' : 'Transverse / L',
    lines: keys.map((k) =>
      series(
        labels[k],
        showDelta.value
          ? r.xy[k].map((q, i, a) => [(100 * i) / (a.length - 1), (q[1] - r.xy.target[i][1]) * r.length])
          : r.xy[k],
        byType[k],
      ),
    ),
  }))
  // Share both axes so A/B differences are not amplified by autoscaling.
  let low = 0,
    high = showDelta.value ? 100 : 1,
    amplitude = 0
  for (const panel of panels)
    for (const s of panel.lines)
      for (const [x, y] of s.data) {
        low = Math.min(low, x)
        high = Math.max(high, x)
        amplitude = Math.max(amplitude, Math.abs(y))
      }
  const pad = (high - low) * 0.045,
    bound = amplitude * 1.12 || 0.01
  return panels.map((p) => ({ ...p, limits: [-bound, bound], domain: [low - pad, high + pad] }))
})
function chooseProfile({ panel }) {
  id.value = currentGrid.value.rows[panel].id
  channel.value = -1
  document.getElementById('trial-detail')?.scrollIntoView({ block: 'start' })
}
const panels = computed(() => {
  const d = t.value,
    len = d.seam_mm
  const draw = (fn) =>
    keys.map((k) =>
      series(
        labels[k],
        d[k].map((q, i) => fn(q, i, d[k].length)),
        byType[k],
      ),
    )
  const a = [
    {
      title: '局部轨迹',
      xlabel: 'Longitudinal / L',
      ylabel: 'Transverse / L',
      lines: draw((q) => q.slice(0, 2)),
    },
    ...channelTitles.map((title, k) => ({
      title,
      xlabel: 'Relative time / %',
      ylabel: units[k],
      lines: draw((q, i, n) => [(100 * i) / (n - 1), q[k] * axisScale(k, len)]),
    })),
  ]
  return channel.value < 0 ? a : [a[channel.value]]
})
const deviation = computed(() => {
  const samples = d.value.samples
  const groups = [...new Set(samples.map((r) => r.geometry))]
  return ['A', 'B']
    .flatMap((k) =>
      groups.map((g) => {
        const rows = samples.filter((r) => r.geometry === g && r.side === k)
        return {
          title: studio.overview.geometry[g] + ' · ' + k,
          integer: true,
          xlabel: 'Trial index',
          ylabel: 'ADE / mm',
          lines: order.map((key) =>
            series(
              labels[key],
              rows.map((r, i) => [i + 1, r.ade[key]]),
              byType[key],
              { onlyDots: true, r: 3.65, solid: key === 'corrected' },
            ),
          ),
        }
      }),
    )
    .filter((p) => p.lines[0].data.length)
})
const metric = ref('ade_mm')
const methods = ['无经验反馈', '终点反馈', '阶段反馈', '先验反馈']
function groupMetric(field) {
  const data = d.value.runs
  const groups = new Map()
  for (const r of data) {
    const k = [legend(r), r.iterations, r.seed].join('-')
    if (!groups.has(k) || r.name === studio.policy) groups.set(k, r)
  }
  const records = [...groups.values()].filter((r) => r.iterations === d.value.policy.iterations)
  return methods
    .map((m, i) => {
      const runs = records.filter((r) => legend(r) === m).sort((a, b) => a.seed - b.seed)
      const vals = runs.map((r) => r[field])
      const mean = vals.reduce((a, b) => a + b, 0) / vals.length
      const sd =
        vals.length > 1
          ? Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / (vals.length - 1))
          : null
      return { m, runs, vals, mean, sd, ink: inks[[4, 1, 0, 2][i]] }
    })
    .filter((s) => s.runs.length)
}
const comparison = computed(() => groupMetric(metric.value))
const metricNames = {
  ade_mm: '相对示范 ADE / mm',
  reference_mm: '相对参考 ADE / mm',
  feature: '相对参考特征误差',
}
const feedbackPlate = computed(() =>
  Object.keys(metricNames).map((key, j) => {
    const groups = groupMetric(key)
    const ticks = groups.map((row, i) => ({
      value: i + 1,
      label: ['无经验', '终点', '阶段', '先验'][methods.indexOf(row.m)],
    }))
    const points = groups.flatMap((r, i) =>
      r.vals.map((x, k) => [i + 1 + 0.11 * (k - (r.vals.length - 1) / 2), x]),
    )
    const bars = groups.flatMap((r, i) => (r.sd == null ? [] : [[i + 1, r.mean - r.sd, r.mean + r.sd]]))
    const means = groups.map((r, i) => [i + 1, r.mean])
    return {
      title: ['示范轨迹偏差', '参考轨迹偏差', '经验特征偏差'][j],
      xlabel: '反馈方式',
      ylabel: j === 2 ? 'Feature MAE' : 'ADE / mm',
      xticks: ticks,
      domain: [0.5, groups.length + 0.5],
      bars,
      lines: [
        series('单次训练', points, 1, { onlyDots: true }),
        series('均值 ± 样本标准差', means, 0, { onlyDots: true, solid: true, r: 3.75 }),
      ],
    }
  }),
)
</script>
<template>
  <h1>{{ title }}</h1>
  <p class="lead">
    {{
      compare
        ? '比较相同训练预算下的策略。空心圆对应单个随机种子，黑点和竖线表示均值及一个样本标准差。'
        : '用未参与训练的仿真示范者评估动作迁移。可逐条比较示范、模型预测和策略补偿后的轨迹。'
    }}
  </p>
  <div class="controls">
    <label
      >模型<select :value="studio.model" @change="loadModel($event.target.value)">
        <option v-for="m in studio.overview.models">{{ m }}</option>
      </select></label
    >
    <label v-if="studio.policy"
      >策略<select v-model="studio.policy">
        <option v-for="p in studio.history.policies" :value="p.name">
          {{ legend(p) }} · 种子 {{ p.seed }} · {{ p.iterations }} 轮
        </option>
      </select></label
    >
    <span class="source" v-if="d">{{ d.samples.length }} 条仿真轨迹</span>
  </div>
  <p v-if="error || trialError" class="error">{{ error || trialError }}</p>
  <p v-if="!studio.policy">本模型还没有策略记录。<a href="#residual">训练策略 →</a></p>
  <template v-if="d">
    <template v-if="compare">
      <Pane title="不同反馈方式的执行偏差" graphic :name="studio.policy + '-strategies'">
        <Plate :panels="feedbackPlate" />
        <template #caption
          >每次训练 {{ d.policy.iterations }} 轮。仿真示范者
          {{
            d.operators.join('、')
          }}，各组使用相同的测试轨迹。种子间的离散性不代表焊工间的变异。</template
        >
      </Pane>
      <h2>分组统计</h2>
      <label
        >偏差指标
        <select v-model="metric" aria-label="偏差指标">
          <option v-for="(name, k) in metricNames" :value="k">{{ name }}</option>
        </select></label
      >
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>反馈方式</th>
              <th>随机种子</th>
              <th>均值</th>
              <th>样本标准差</th>
              <th>最小值</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in comparison">
              <td>{{ r.m }}</td>
              <td>{{ r.runs.map((v) => v.seed).join('、') }}</td>
              <td>{{ fmt(r.mean, 6) }}</td>
              <td>{{ fmt(r.sd, 6) }}</td>
              <td>{{ fmt(Math.min(...r.vals), 6) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <details>
        <summary>全部策略和逐次实验原值</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>策略</th>
                <th>种子</th>
                <th>选中更新</th>
                <th>示范 ADE / mm</th>
                <th>参考 ADE / mm</th>
                <th>参考特征误差</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in d.runs">
                <td :title="r.name">{{ legend(r) }}</td>
                <td>{{ r.seed }}</td>
                <td>{{ r.selected }}</td>
                <td>{{ fmt(r.ade_mm, 5) }}</td>
                <td>{{ fmt(r.reference_mm, 5) }}</td>
                <td>{{ fmt(r.feature, 6) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </template>
    <template v-else>
      <Pane
        v-if="currentGrid"
        title="留出工况的配对轨迹"
        graphic
        :name="studio.policy + '-pairs-' + (gridIndex + 1) + (showDelta ? '-delta' : '-xy')"
      >
        <template #tools>
          <select v-model.number="gridIndex" aria-label="选择留出组">
            <option v-for="(page, k) in grids" :key="k" :value="k">
              {{ page.operator }} · 第 {{ page.repeat }} 组{{
                grids.length > 4 ? ' (' + (k + 1) + ')' : ''
              }}
            </option>
          </select>
          <select v-model="showDelta" aria-label="对照形式">
            <option :value="false">归一化轨迹</option>
            <option :value="true">横向偏差</option>
          </select>
        </template>
        <Plate
          :panels="profiles"
          interactive
          @seek="chooseProfile"
          label="同一示范者的基准工况 A 及变化工况 B"
        />
        <template #caption>
          A 为基准工况，B 为变化工况。各图共用坐标范围。{{
            showDelta ? '偏差为各自时长相同比例处的横向位置减去示范值。' : 'L 为接头长度。'
          }}
          点击子图查看各通道。
        </template>
      </Pane>
      <div id="trial-detail" style="scroll-margin-top: 80px"></div>
      <Pane v-if="t" title="轨迹对照" :name="studio.policy + '-' + id + '-study'" graphic>
        <template #tools>
          <select v-model="id" aria-label="留出示范">
            <option v-for="r in held" :value="r.id">{{ label(r) }}</option>
          </select>
          <select v-model.number="channel" aria-label="轨迹通道">
            <option :value="-1">全部通道</option>
            <option v-for="(name, i) in ['局部轨迹', ...names]" :value="i">{{ name }}</option>
          </select>
        </template>
        <Plate :panels="panels" />
        <template #caption
          >按各自时长归一化，保留时间顺序。示范长度 {{ t.seam_mm }} mm，时长
          {{ fmt(t.duration_demo) }} s，预测时长 {{ fmt(t.duration) }} s。</template
        >
      </Pane>
      <Pane title="留出工况的逐条位置偏差" :name="studio.policy + '-ade'" graphic>
        <Plate :panels="deviation" />
        <template #caption
          >横坐标为同工况下的示范编号。A 为基准工况，B
          为变化工况。每个点是同一条轨迹上各时刻三维局部位置偏差的平均值。</template
        >
      </Pane>
      <h2>以示范为参照</h2>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>方法</th>
              <th>ADE / mm</th>
              <th>P95 / mm</th>
              <th>特征偏差</th>
              <th>成对差分偏差</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="k in order" :key="k">
              <td>{{ labels[k] }}</td>
              <td v-for="col in ['local_ade_mm', 'local_p95_mm', 'feature_mae', 'pair_mae']">
                {{ fmt(d.metrics[k][col], 5) }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="caption">
        ADE 为三维局部位置偏差的均值，P95 为第 95
        百分位。特征偏差按七项特征尺度归一化。结果仅对应留出的仿真示范。
      </p>
      <details>
        <summary>七项经验特征偏差</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>特征</th>
                <th v-for="k in order">{{ labels[k] }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(name, i) in d.features">
                <td>{{ name }}</td>
                <td v-for="k in order">{{ fmt(d.metrics[k].by_feature[i], 6) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
      <details>
        <summary>逐条轨迹的平均位置偏差</summary>
        <div class="tablebox">
          <table>
            <thead>
              <tr>
                <th>示范</th>
                <th v-for="k in order">{{ labels[k] }}</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="s in d.samples" :class="{ current: id === s.id }">
                <td>
                  <button class="textbtn" @click="id = s.id">{{ s.id }}</button>
                </td>
                <td v-for="k in order">{{ fmt(s.ade[k], 4) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </details>
    </template>
    <div class="controls">
      <button class="textbtn" @click="downloadJson(studio.policy + '-study', d)">实验记录 ↓</button>
      <a :href="method('rollouts', { policy: studio.policy })">原始轨迹 ↓</a>
      <a v-if="studio.overview.legacy" href="#results">视频轨迹六联图 →</a>
    </div>
  </template>
</template>
