<script setup>
import { request, fmt } from './research.js'
import { ref, shallowRef, watch } from 'vue'
import { score, avg } from './forecast.js'
const props = defineProps({ run: Object, qc: Object, study: Object, epoch: Number })
const comparison = shallowRef(),
  warning = ref('')
watch(
  () => [props.run.id, props.study, props.epoch],
  async (_, prev, clean) => {
    const controller = new AbortController()
    clean(() => controller.abort())
    const get = (q) => request('agent-study', q, null, controller.signal)
    comparison.value = null
    warning.value = ''
    const { run, qc, study, epoch } = props
    if (!qc?.source_digest || !study) return
    try {
      const ids = run.runs.slice(run.runs.indexOf(run.id) + 1)
      for (const id of ids) {
        const other = await get({ id })
        if (
          other?.graph !== qc.source_digest ||
          other.corpus !== qc.origin ||
          other.status !== 'complete' ||
          other.epoch < epoch ||
          !['base', 'schema', 'seed', 'epochs', 'lora'].every((k) => other[k] === run[k])
        )
          continue
        const [g, p] = await Promise.all(
          ['graph', 'predictions'].map((part) => get({ id, part, epoch })),
        )
        if (p.corpus !== g.id || p.id !== id || p.epoch !== epoch) continue
        const old = study.refs.map((r) => {
          const row = g.rows.find(
            (x) => x.split === 'validation' && x.code === r.code && x.sha256 === r.sha256,
          )
          if (
            !row ||
            JSON.stringify(row.times) !== JSON.stringify(r.times) ||
            JSON.stringify(row.xy) !== JSON.stringify(r.xy)
          )
            return null
          return score(p.rows.find((x) => x.code === r.code)?.pred, r.xy.slice(32))
        })
        if (!old.every(Boolean)) continue
        if (controller.signal.aborted) return
        comparison.value = {
          id,
          train: other.train,
          windows: old,
          wins: old.filter((x, i) => x.ade > study.model.windows[i].ade).length,
          ade: avg(old.map((x) => x.ade)),
          fde: avg(old.map((x) => x.fde)),
        }
        break
      }
    } catch (e) {
      if (!controller.signal.aborted) warning.value = e.message
    }
  },
  { immediate: true },
)
function delta(k) {
  const a = comparison.value[k]
  if (!a) return '—'
  const d = 100 * (props.study.model[k] / a - 1)
  return (d > 0 ? '+' : '') + fmt(d, 2) + '%'
}
</script>
<template>
  <div v-if="comparison">
    <h3>清洗对预测误差的影响</h3>
    <p>
      固定基座、随机种子和训练轮次，以原片摘要、时间序列及全部坐标一致的
      {{ study.refs.length }} 个验证窗比较两次训练。两组均排除异常验证窗，避免因改变评分样本而高估收益。
    </p>
    <table class="research-table">
      <caption>
        表 7b　相同验证窗口的清洗对照（第
        {{
          epoch
        }}
        轮）
      </caption>
      <thead>
        <tr>
          <th>训练数据</th>
          <th>训练窗</th>
          <th>ADE</th>
          <th>FDE</th>
          <th>实验记录</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>原始</th>
          <td>{{ comparison.train }}</td>
          <td>{{ fmt(comparison.ade, 5) }}</td>
          <td>{{ fmt(comparison.fde, 5) }}</td>
          <td>{{ comparison.id }}</td>
        </tr>
        <tr>
          <th>清洗后</th>
          <td>{{ run.train }}</td>
          <td>{{ fmt(study.model.ade, 5) }}</td>
          <td>{{ fmt(study.model.fde, 5) }}</td>
          <td>{{ run.id }}</td>
        </tr>
        <tr>
          <th>相对变化</th>
          <td>—</td>
          <td>{{ delta('ade') }}</td>
          <td>{{ delta('fde') }}</td>
          <td>{{ comparison.wins }} / {{ study.refs.length }} 窗 ADE 下降</td>
        </tr>
      </tbody>
    </table>
    <p>
      过滤后重新估计运动基元并训练策略，每轮更新次数随训练窗数改变。差值反映整个清洗流程的影响，无法单独归因于某条过滤规则。
    </p>
    <details>
      <summary>逐窗误差</summary>
      <table class="research-table">
        <thead>
          <tr>
            <th>窗口</th>
            <th>原始 ADE</th>
            <th>清洗后 ADE</th>
            <th>变化量</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(r, i) in study.refs" :key="r.code">
            <th>{{ r.code }}</th>
            <td>{{ fmt(comparison.windows[i].ade, 5) }}</td>
            <td>{{ fmt(study.model.windows[i].ade, 5) }}</td>
            <td>{{ fmt(study.model.windows[i].ade - comparison.windows[i].ade, 5) }}</td>
          </tr>
        </tbody>
      </table>
    </details>
  </div>
  <p v-if="warning" role="status">{{ warning }}</p>
</template>
