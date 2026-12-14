<script setup>
import { ref, computed, watch } from 'vue'
import { request, fmt, downloadJson, studio } from './research.js'
import { decode } from './direction.js'
import { series } from './paper.js'
import Plate from './Plate.vue'
import Pane from './Pane.vue'
const props = defineProps({ s: Object, p: Object, head: Object })
const code = ref(props.p.rows[0].code),
  answer = ref(null),
  busy = ref(false),
  err = ref(''),
  source = ref('replay'),
  jpeg = ref(),
  coords = ref()
const selected = computed(() => props.p.rows.find((r) => r.code === code.value))
const log = computed(() => {
  let rows = props.s.timings || []
  return (
    answer.value && !rows.some((d) => d.at === answer.value.at) ? [...rows, answer.value] : rows
  ).slice(-100)
})
const hot = computed(() => log.value.filter((d) => !d.cold))
const median = computed(() => {
  const a = hot.value.map((x) => x.policy_ms).sort((a, b) => a - b)
  return a.length ? (a[Math.floor(a.length / 2)] + a[Math.floor((a.length - 1) / 2)]) / 2 : null
})
const blocks = computed(() => {
  const a = answer.value
  if (!a) return []
  const curves = [
    ['输入前段', a.observed, 0],
    ['在线输出', a.pred, 1],
  ]
  return [2, 0, 1].map((j) => ({
    title: ['水平分量', '垂直分量', '画面轨迹'][j],
    xlabel: j === 2 ? 'x / W' : '采样步',
    ylabel: ['x / W', 'y / H', '1 − y / H'][j],
    equal: j === 2,
    lines: curves.map(([k, xy, i]) =>
      series(
        k,
        xy.map(([x, y], h) => (j === 2 ? [x, 1 - y] : [h + 1 + 32 * i, j ? y : x])),
        i,
        { dash: '', dots: true, r: 1.8 },
      ),
    ),
  }))
})
const latency = computed(() => [
  {
    title: '常驻策略时延',
    xlabel: '热请求序号',
    ylabel: '服务计算 / ms',
    integer: true,
    lines: [
      series(
        '策略',
        hot.value.map((r, i) => [i + 1, r.policy_ms]),
        0,
        { solid: true, dots: true },
      ),
    ],
  },
])
watch([code, source, () => props.s.id], () => {
  answer.value = null
  err.value = ''
})
async function run() {
  const id = props.s.id
  busy.value = true
  answer.value = null
  err.value = ''
  try {
    let body = { id, code: code.value }
    if (source.value === 'new') {
      const frame = jpeg.value.files[0],
        file = coords.value.files[0]
      if (!frame || !file) throw Error('请选择前段图像与坐标文件')
      const data = await new Promise((ok, fail) => {
        const r = new FileReader()
        r.onload = () => ok(r.result.split(',')[1])
        r.onerror = fail
        r.readAsDataURL(frame)
      })
      const xyz = JSON.parse(await file.text())
      body = { id, jpeg: data, xy: Array.isArray(xyz) ? xyz : xyz.xy }
    }
    const res = await request('online', {}, body)
    if (id === props.s.id && res.prior === props.s.prior) {
      answer.value = props.head
        ? {
            ...res,
            raw: res.pred,
            ...decode(props.head, 'selected', res.observed, res.pred),
          }
        : res
    } else throw Error('实验版本已改变，请重新生成')
  } catch (e) {
    err.value = e.message
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <section class="online">
    <h3>在线生成　<span>图像域 · 32 步前段 → 32 步预测</span></h3>
    <div class="agent-row">
      <select v-model="source" aria-label="在线输入" :disabled="busy">
        <option value="replay">验证窗盲回放</option>
        <option value="new">新观测</option>
      </select>
      <label v-if="source === 'replay'"
        >前段
        <select aria-label="在线窗口" v-model="code" :disabled="busy">
          <option v-for="x in p.rows" :value="x.code">{{ x.code }}</option>
        </select></label
      >
      <template v-else
        ><label
          >前段第 16 帧 <input ref="jpeg" type="file" accept="image/jpeg" :disabled="busy"
        /></label>
        <label
          >32×2 画幅坐标 <input ref="coords" type="file" accept=".json" :disabled="busy" /></label
      ></template>
      <button
        class="primary"
        :disabled="busy || !!studio.busy || s.control?.status === 'running'"
        @click="run"
      >
        {{ busy ? '策略推理中…' : '生成轨迹' }}
      </button>
      <button v-if="answer" class="textbtn" @click="downloadJson('online-' + answer.at, answer)">
        导出在线预测
      </button>
    </div>
    <p v-if="source === 'new'" class="notation">
      JPEG 图像及 JSON 数组 [[x₁,y₁],…,[x₃₂,y₃₂]]。坐标以画面左上为原点，分别除以宽和高。
    </p>
    <p v-if="err" role="alert">{{ err }}</p>
    <p class="notation">
      训练图 {{ s.prior.slice(0, 14) }}　·　{{ s.train }} 条示范　·　冻结策略
      {{ s.id }}
    </p>
    <p v-if="answer" class="run-note" role="status">
      <template v-if="head">方向校正 · 主干权重 {{ fmt(answer.gate, 4) }} · </template>
      {{ answer.cold ? '冷启动' : '热请求' }}　策略 {{ answer.policy_ms }} ms　服务总计
      {{ answer.total_ms }} ms　读取 {{ answer.paths }} 条路径
    </p>
    <Pane v-if="answer" title="当前请求的连续轨迹" name="online-trajectory" graphic
      ><Plate :panels="blocks" /><template #caption
        >由当前前段现场计算。下方独立显示各轮验证输出。</template
      ></Pane
    >
    <details v-if="log.length" :open="!!answer">
      <summary>服务实测　热请求 {{ hot.length }} 次　策略时延中位数 {{ fmt(median) }} ms</summary>
      <Pane v-if="hot.length" title="在线推理时延" name="policy-time" graphic
        ><Plate :panels="latency" /><template #caption
          >策略计时包含图像解码、技能图和观测编码及同步前向计算。服务总计另含前段读取和首次模型加载，不含客户端网络。仅保留最近
          100 次请求。</template
        ></Pane
      >
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>请求时间</th>
              <th>前段</th>
              <th>状态</th>
              <th>策略 / ms</th>
              <th>服务总计 / ms</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="d in [...log].reverse()">
              <td>{{ new Date(d.at * 1000).toLocaleTimeString() }}</td>
              <td>{{ d.code || '新观测' }}</td>
              <td>{{ d.cold ? '冷' : '热' }}</td>
              <td>{{ d.policy_ms }}</td>
              <td>{{ d.total_ms }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </section>
</template>
<style scoped>
.online {
  margin: 14px 0 25px;
  border-top: 1px solid #c7d3de;
}
.online h3 span {
  font-size: 15px;
  color: #47637b;
  font-weight: 500;
}
.online .run-note {
  font-variant-numeric: tabular-nums;
  color: #00639a;
}
.online input {
  width: 205px;
}
.online .study-scroll {
  max-height: 230px;
}
</style>
