<script setup>
import { computed, ref, shallowRef } from 'vue'
import { fmt, csv } from './research.js'
import { measured } from './studyMetrics.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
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
