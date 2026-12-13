<script setup>
import { computed, ref, onMounted, onUnmounted, shallowRef } from 'vue'
import { useRecord, studio, fmt, csv, videoNo } from './research.js'
import { evaluate, measured } from './studyMetrics.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import Legacy from './Legacy.vue'
import StudySummary from './StudySummary.vue'
const tabs = computed(() => [
  ['analysis', '手法识别'],
  ...(studio.overview.legacy ? [['videos', '视频预测']] : []),
  ...(studio.history ? [['generation', '动作生成']] : []),
  ['hardware', '实机跟随'],
])
const part = ref('analysis')
function update() {
  const k = location.hash.split('/')[1]
  if (k === 'method') return
  part.value = tabs.value.some(([v]) => v === k) ? k : 'analysis'
}
onMounted(() => {
  update()
  window.addEventListener('hashchange', update)
})
onUnmounted(() => window.removeEventListener('hashchange', update))
const { data, error } = useRecord('dataset', () => ({}))
const audit = computed(() => (data.value ? evaluate(data.value) : null))
const pc = (n) => fmt(n * 100, 1) + '%'
const difference = (m) => fmt((m.average - audit.value.models[1].average) * 100, 1)
const plots = computed(() => {
  const models = audit.value.models
  return [
    {
      title: '训练收敛',
      xlabel: '全批次更新次数',
      ylabel: '交叉熵 / nat',
      integer: true,
      lines: models.slice(1).map((m, i) => series(m.title, m.loss, i)),
    },
    {
      title: '来源等权一致率',
      xlabel: '模型编号',
      ylabel: '一致率 / %',
      domain: [0.5, models.length + 0.5],
      limits: [0, 105],
      xticks: models.map((m, i) => ({ value: i + 1, label: String(i + 1) })),
      lines: [
        series(
          '',
          models.map((m, i) => [i + 1, m.average * 100]),
          0,
          { onlyDots: true, r: 5, solid: true },
        ),
      ],
      bars: models.flatMap((m, i) => (m.ci ? [[i + 1, m.ci[0] * 100, m.ci[1] * 100]] : [])),
    },
  ]
})
const path = shallowRef(null),
  issue = ref(''),
  file = ref('')
async function importTrack(e) {
  const f = e.target.files[0]
  if (!f) return
  path.value = null
  issue.value = ''
  file.value = ''
  try {
    if (f.size > 16 * 1024 * 1024) throw Error('单次读取上限为 16 MB')
    path.value = measured(await f.text())
    file.value = f.name
  } catch (err) {
    issue.value = err.message
  }
  e.target.value = ''
}
const graphs = computed(() => {
  const p = path.value.points,
    stride = Math.max(1, Math.ceil(p.length / 2000)),
    rows = p.filter((r, i) => i % stride === 0 || i === p.length - 1)
  const lines = [
    ['参考', 1],
    ['实测', 4],
  ]
  return [
    ...['X', 'Y', 'Z'].map((k, j) => ({
      title: k + ' 轴跟随',
      xlabel: '时间 / s',
      ylabel: k + ' / mm',
      lines: lines.map(([name, pos], i) =>
        series(
          name,
          rows.map((r) => [r[0], r[pos + j]]),
          i,
        ),
      ),
    })),
    {
      title: '三维位置误差',
      xlabel: '时间 / s',
      ylabel: '距离 / mm',
      lines: [
        series(
          '误差',
          rows.map((r) => [r[0], r[7]]),
          2,
        ),
      ],
    },
    {
      title: '平面投影',
      xlabel: 'X / mm',
      ylabel: 'Y / mm',
      equal: true,
      lines: lines.map(([name, pos], i) =>
        series(
          name,
          rows.map((r) => [r[pos], r[pos + 1]]),
          i,
        ),
      ),
    },
    {
      title: '误差经验分布',
      xlabel: '距离 / mm',
      ylabel: '累计比例 / %',
      limits: [0, 100],
      lines: [
        series(
          '分布',
          p
            .map((r) => r[7])
            .sort((a, b) => a - b)
            .map((v, i) => [v, ((i + 1) * 100) / p.length])
            .filter((v, i) => i % stride === 0 || i === p.length - 1),
          2,
        ),
      ],
    },
  ]
})
function template() {
  csv('TCP-template', [['t_s', 'ref_x_mm', 'ref_y_mm', 'ref_z_mm', 'tcp_x_mm', 'tcp_y_mm', 'tcp_z_mm']])
}
</script>
<template>
  <nav class="views eval-tabs" aria-label="实验类型">
    <a
      v-for="[k, name] in tabs"
      :key="k"
      :href="'#results/' + k"
      :aria-current="part === k ? 'page' : null"
      >{{ name }}</a
    >
  </nav>
  <template v-if="part === 'analysis'">
    <p v-if="error" class="error" role="alert">{{ error }}</p>
    <p v-else-if="audit?.issue" role="alert" class="error">{{ audit.issue }}</p>
    <template v-else-if="audit">
      <h3>跨原片分类对照</h3>
      <p class="notation">
        {{ audit.train.length }} 段训练，{{ audit.val.length }} 段验证，验证集含
        {{ audit.ids.length }}
        部独立原片。浏览器按当前数据重算四分类线性模型，固定零初始化、全批次梯度下降、步长 0.2、120
        次更新。时窗编码只用画面操作、语音和字幕的覆盖率，文字内容不进入分类器。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            特征消融 · 对照目标为自动标签，增量相对仅轨迹模型
          </caption>
          <thead>
            <tr>
              <th>编号</th>
              <th>输入方案</th>
              <th>一致片段</th>
              <th>来源等权</th>
              <th>95% 区间</th>
              <th>增量 / 百分点</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(m, i) in audit.models" :key="m.title">
              <td>{{ i + 1 }}</td>
              <td>{{ m.title }}</td>
              <td>{{ m.count }} / {{ audit.val.length }}</td>
              <td>{{ pc(m.average) }}</td>
              <td>{{ m.ci ? m.ci.map(pc).join(' – ') : '—' }}</td>
              <td>{{ i === 0 ? '—' : difference(m) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <Pane title="小样本识别消融" graphic name="motion-ablation"
        ><Plate :panels="plots" :columns="2" />
        <template #caption
          >先计算每部验证视频的一致率，再按视频等权平均。误差线为按原片有放回重采样的 95%
          百分位区间，仅对 2 至 5 个来源枚举。小样本区间只作描述。</template
        ></Pane
      >
      <p class="finding">
        验证集未覆盖{{
          data.classes
            .filter((c, i) => !audit.val.some((r) => r.y === i))
            .map((k) => data.labels[k])
            .join('、') || '的类别为零'
        }}。自动标签依赖几何和讲解，不能据此估计人工真值准确率。
      </p>
      <div class="study-scroll">
        <table class="research-table">
          <caption>
            逐片段预测 · 选择样本可回看视频与文稿
          </caption>
          <thead>
            <tr>
              <th>视频 / 片段</th>
              <th>自动标签</th>
              <th v-for="m in audit.models.slice(1)" :key="m.title">{{ m.title }}</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(r, i) in audit.val" :key="r.id">
              <td>
                <a
                  :href="
                    '?sample=' +
                    encodeURIComponent(videoNo(r.video) + '-' + String(r.index + 1).padStart(2, '0')) +
                    '#dataset'
                  "
                  >{{ videoNo(r.video) }} / {{ r.index + 1 }}</a
                >
              </td>
              <td>{{ data.labels[r.label] }}</td>
              <td
                v-for="m in audit.models.slice(1)"
                :key="m.title"
                :class="{ decrease: !m.correct[i] }"
              >
                {{ data.labels[data.classes[m.pred[i]]] }}
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
    <p v-else>{{ data ? '没有同时满足训练及验证条件的样本。' : '正在读取划分记录…' }}</p>
  </template>
  <Legacy v-else-if="part === 'videos'" />
  <template v-else-if="part === 'generation'">
    <StudySummary topic="generation" />
    <div class="crossrefs">
      <a href="#training/analysis">查看逐轮损失</a><a href="#learning/analysis">检查连续轨迹</a>
    </div>
  </template>
  <template v-else>
    <h3>实机轨迹跟随 · 离线复核</h3>
    <p class="notation">
      导入同一坐标系、同一时刻的参考位置和实测
      TCP，时间用秒，位置用毫米。文件只在当前浏览器处理，不发送运动指令。
    </p>
    <div class="controls">
      <label class="btn primary"
        >导入同步 CSV<input
          aria-label="导入同步 CSV"
          type="file"
          hidden
          accept=".csv,text/csv"
          @change="importTrack"
      /></label>
      <button @click="template">下载表头模板</button>
    </div>
    <p v-if="issue" class="error" role="alert">{{ issue }}</p>
    <template v-if="path">
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>实测来源</th>
              <th>采样点</th>
              <th>ADE / mm</th>
              <th>FDE / mm</th>
              <th>P95 / mm</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>{{ file }}</td>
              <td>{{ path.points.length }}</td>
              <td>{{ fmt(path.ade, 3) }}</td>
              <td>{{ fmt(path.fde, 3) }}</td>
              <td>{{ fmt(path.p95, 3) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <Pane title="实测 TCP 跟随结果" graphic name="tcp-following"
        ><Plate :panels="graphs" /><template #caption
          >指标使用全部同步点，曲线最多抽取约 2 000 点展示。累计比例按完整误差序列计算。</template
        ></Pane
      >
    </template>
    <p v-else class="finding">尚未载入实机日志，暂无可报告的实测指标。</p>
  </template>
</template>
