<script setup>
import { computed } from 'vue'
import { studio, fmt, useRecord, videoNo } from './research.js'
import { quantile, mean } from './studyMetrics.js'
import Evidence from './Evidence.vue'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import { series } from './paper.js'
const props = defineProps({ topic: String, steps: Array })
const first = computed(() =>
  ['perception', 'recognition', 'techniques', 'trajectory'].includes(props.topic),
)
const second = computed(() => ['discovery', 'detect', 'patterns', 'net'].includes(props.topic))
const third = computed(() => ['generation', 'encoding', 'training', 'learning'].includes(props.topic))
const { data: batch, error } = useRecord('dataset', () =>
  ['dataset', 'overview', 'perception', 'techniques'].includes(props.topic) ? {} : null,
)
const { data: motion, error: motionError } = useRecord('motion', () => (first.value ? {} : null))
const d = computed(() => studio.report)
const h = computed(() => studio.history?.model)
const baseline = computed(() => studio.history?.baseline)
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
const comparison = computed(() =>
  [
    ['平均位移误差 / L', 'ade'],
    ['归一化特征 MAE', 'feature_mae'],
    ['时长 MAE / s', 'time_mae'],
  ].map(([name, key]) => {
    const old = baseline.value?.test?.[key],
      now = h.value?.test?.[key]
    return { name, old, now, delta: old && now != null ? ((old - now) / old) * 100 : null }
  }),
)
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
const profile = computed(() =>
  ['advance', 'lateral', 'slow'].map((k, j) => {
    const segments = d.value.clips.flatMap((c) => c.segments)
    return {
      title: ['相对推进', '横向极差', '慢速比例'][j],
      xlabel: '动作段序号',
      ylabel: ['Δs / Δτ', 'Δd / L', '慢速帧占比'][j],
      integer: true,
      lines: [
        series(
          '动作段',
          segments.map((s, i) => [i + 1, s.features[k]]),
          0,
          { onlyDots: true, solid: true, r: 4 },
        ),
      ],
    }
  }),
)
const curve = computed(() => studio.history?.history?.trajectory || [])
const timeline = computed(() =>
  ['ade', 'feature_mae', 'time_mae'].map((k, j) => ({
    title: ['空间偏差', '特征偏差', '时长偏差'][j],
    xlabel: 'Epoch',
    ylabel: ['ADE / L', 'Feature MAE', 'MAE / s'][j],
    integer: true,
    marks: [h.value.selected.epoch],
    lines: [
      series(
        '验证集',
        curve.value.map((r) => [r.epoch, r.validation[k]]),
        0,
        { dots: true },
      ),
    ],
  })),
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
  <template v-if="topic === 'overview' && batch">
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          表 1　研究数据来源及可验证范围
        </caption>
        <thead>
          <tr>
            <th>研究对象</th>
            <th>实际数据</th>
            <th>主要输出</th>
            <th>评价边界</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><a href="#dataset">教学视频</a></td>
            <td>{{ batch.sources.length }} 部 · {{ batch.rows.length }} 个窗口</td>
            <td>四类运枪手法</td>
            <td>自动标签一致性</td>
          </tr>
          <tr v-if="d">
            <td><a href="#discovery">研究片段</a></td>
            <td>{{ d.counts.archive }} 段 · {{ d.counts.accepted }} 条有效轨迹</td>
            <td>{{ d.counts.patterns }} 个候选模式</td>
            <td>跨来源重复观测</td>
          </tr>
          <tr v-if="h">
            <td><a href="#generation">动作监督</a></td>
            <td>
              {{ studio.overview.dataset }} · {{ studio.overview.samples.length }} 条{{
                h.kind === 'simulation' ? '仿真' : ''
              }}示范
            </td>
            <td>{{ h.backend }} 参考轨迹</td>
            <td>留出集运动误差</td>
          </tr>
          <tr>
            <td><a href="#results/hardware">实机复现</a></td>
            <td>本地同步 TCP 日志</td>
            <td>三轴跟随偏差</td>
            <td>只统计导入的实测数据</td>
          </tr>
        </tbody>
      </table>
    </div>
    <Pane v-if="typical.length" title="四种运枪手法的代表轨迹" graphic name="representative-motion"
      ><Plate :panels="typical" :columns="2" />
      <template #caption
        >归一化时间网格上与同类其余样本平均距离最小的片段。图中恢复像素尺度，起点为实心点，终点为空心点。</template
      ></Pane
    >
  </template>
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
  <template v-if="second && d">
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          研究片段筛选 ·
          {{
            d.version
          }}
        </caption>
        <thead>
          <tr>
            <th>入库片段</th>
            <th>候选片段</th>
            <th>有效轨迹</th>
            <th>动作段</th>
            <th>跨源模式</th>
            <th>图谱规模</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>{{ d.counts.archive }}</td>
            <td>{{ d.counts.candidates }}</td>
            <td>{{ d.counts.accepted }}</td>
            <td>{{ d.counts.segments }}</td>
            <td>{{ d.counts.patterns }}</td>
            <td>{{ d.graph.nodes.length }} 节点 · {{ d.graph.edges.length }} 边</td>
          </tr>
        </tbody>
      </table>
    </div>
    <Pane
      v-if="topic === 'discovery' && d.counts.segments"
      title="动作段特征分布"
      graphic
      name="discovery-profile"
      ><Plate :panels="profile" :legend="false" />
      <template #caption
        >同一列序号对应同一动作段。先按片段内观测位移 L 和持续时间归一化，τ 为相对时间。</template
      ></Pane
    >
  </template>
  <template v-if="third && h">
    <p class="evidence-label">
      {{ studio.model }}　·　{{ h.kind === 'simulation' ? '仿真动作监督' : '动作监督' }}
      {{ studio.overview.dataset }}　·　图文训练 {{ h.archive_caption_count ?? 0 }} 条　·　图文验证
      {{ h.archive_validation_count ?? 0 }} 条
    </p>
    <div v-if="h.test && baseline?.test && h.data_sha256 === baseline.data_sha256" class="study-scroll">
      <table class="research-table">
        <caption>
          留出集对照 · 误差越低越好，改善率按相对基线的降幅计算
        </caption>
        <thead>
          <tr>
            <th>指标</th>
            <th>独立 CNN</th>
            <th>{{ h.backend }}</th>
            <th>相对改善</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in comparison" :key="r.name">
            <td>{{ r.name }}</td>
            <td>{{ fmt(r.old, 6) }}</td>
            <td>{{ fmt(r.now, 6) }}</td>
            <td :class="{ decrease: r.delta < 0 }">
              {{ r.delta > 0 ? '+' : '' }}{{ fmt(r.delta, 1) }}%
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <Pane
      v-if="topic === 'generation' && curve.length"
      title="验证集误差随迭代的变化"
      graphic
      name="model-validation"
      ><Plate :panels="timeline" :legend="false" />
      <template #caption
        >竖虚线指示选中检查点。以验证集 ADE 加 0.01 倍特征误差选优，测试集不参与选择。</template
      ></Pane
    >
  </template>
</template>
