<script setup>
import { computed } from 'vue'
import { fmt, useRecord, videoNo } from './research.js'
import { quantile, mean } from './studyMetrics.js'
import Evidence from './Evidence.vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'
const props = defineProps({ topic: String, steps: Array })
const first = computed(() =>
  ['perception', 'recognition', 'techniques', 'trajectory'].includes(props.topic),
)
const { data: batch, error } = useRecord('dataset', () =>
  ['dataset', 'overview', 'perception', 'techniques'].includes(props.topic) ? {} : null,
)
const { data: motion, error: motionError } = useRecord('motion', () => (first.value ? {} : null))
const labels = ['straight', 'zigzag', 'crescent', 'triangle']
const paired = computed(
  () => motion.value?.clips.flatMap((s) => s.segments.filter((r) => r.baseline)) || [],
)
const group = (items) => [
  ...labels.map((k) => items.filter((x) => x.label === k).length),
  items.filter((x) => labels.includes(x.label)).length,
]
const before = computed(() => group(paired.value.map((s) => s.baseline)))
const after = computed(() => group(paired.value))
const typical = computed(() =>
  labels.flatMap((k, i) => {
    const samples =
      batch.value?.rows.filter(
        (r) => r.label === k && r.x && ['train', 'validation'].includes(r.split),
      ) || []
    if (!samples.length) return []
    // Use a medoid among time-normalized tracks, not a manually chosen example.
    const cost = (r) =>
      samples.reduce(
        (a, s) => a + mean(s.x.map((p, j) => Math.hypot(p[0] - r.x[j][0], p[1] - r.x[j][1]))),
        0,
      )
    const r = samples.map((s) => [cost(s), s]).sort((a, b) => a[0] - b[0])[0][1]
    return [
      {
        title: batch.value.labels[k] + ' · ' + videoNo(r.video) + ' / ' + (r.index + 1),
        xlabel: '推进位移 / px',
        ylabel: '横向位移 / px',
        equal: true,
        lines: [
          series(
            '轨迹',
            r.trace.map((p) => p.slice(1)),
            0,
          ),
          series('起点', [r.trace[0].slice(1)], 2, { onlyDots: true, solid: true, r: 4 }),
          series('终点', [r.trace.at(-1).slice(1)], 1, { onlyDots: true, r: 4 }),
        ],
      },
    ]
  }),
)
const featureStats = computed(() =>
  [
    ['advance', '推进速度 / px·s⁻¹'],
    ['amplitude', '半幅 / px'],
    ['frequency', '频率 / Hz'],
    ['dwell', '累计停留 / s'],
  ].map(([k, label]) => {
    const x = motion.value.clips
      .flatMap((c) => c.segments)
      .filter((r) => labels.includes(r.label))
      .map((r) => r.features?.[k])
      .filter(Number.isFinite)
    return { label, n: x.length, values: [0.25, 0.5, 0.75].map((q) => fmt(quantile(x, q), 3)) }
  }),
)
</script>
<template>
  <p role="alert" class="error" v-if="error || motionError">{{ error || motionError }}</p>
  <template v-if="first && paired.length">
    <div v-if="topic !== 'trajectory'" class="study-scroll">
      <table class="research-table">
        <caption>
          同窗对照　{{
            motion.clips.length
          }}
          部视频 ·
          {{
            paired.length
          }}
          个可比窗口
        </caption>
        <thead>
          <tr>
            <th>测量版本</th>
            <th v-for="k in labels" :key="k">{{ motion.labels[k] }}</th>
            <th>四类合计</th>
            <th>候选覆盖率</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="([name, arr], i) in [
              ['初测', before],
              ['重测', after],
            ]"
            :key="name"
          >
            <td>{{ name }}</td>
            <td v-for="(n, k) in arr" :key="k">{{ n }}</td>
            <td>{{ fmt((100 * arr[4]) / paired.length, 1) }}%</td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-else class="study-scroll">
      <table class="research-table">
        <caption>
          片段特征分布 · 仅统计可观测数值
        </caption>
        <thead>
          <tr>
            <th>特征</th>
            <th>有效片段</th>
            <th>第 25 百分位</th>
            <th>中位数</th>
            <th>第 75 百分位</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in featureStats" :key="m.label">
            <td>{{ m.label }}</td>
            <td>{{ m.n }}</td>
            <td v-for="(v, i) in m.values" :key="i">{{ v }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-if="topic !== 'trajectory'" class="finding">
      四类候选覆盖率变化 {{ after[4] > before[4] ? '+' : ''
      }}{{ fmt((100 * (after[4] - before[4])) / paired.length, 1) }}
      个百分点。初测与重测同时涉及定位和类别规则变化，不能分解为单项算法增益。
    </p>
    <Pane
      v-if="topic === 'perception' && typical.length"
      title="运枪手法的类内代表片段"
      graphic
      name="technique-medoids"
      ><Plate :panels="typical" :columns="2" /><template #caption
        >选择等时采样后类内平均距离最小的轨迹。起止点分别标记为实心和空心圆。</template
      ></Pane
    >
  </template>
  <Evidence v-if="topic === 'techniques' && batch" :data="batch" />
</template>
