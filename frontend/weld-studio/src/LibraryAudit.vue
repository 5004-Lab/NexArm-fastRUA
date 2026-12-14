<script setup>
import { computed, ref, shallowRef, onMounted, onUnmounted, watch } from 'vue'
import { studio, root, csv, request, fmt, videoNo } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import MatrixPlot from './MatrixPlot.vue'
const data = shallowRef([]),
  err = ref(''),
  filter = ref(''),
  page = ref(1),
  ctl = new AbortController()
const clips = computed(() => new Map(studio.overview.clips.map((c) => [c.id, c])))
const cleaning = ref({}),
  run = ref(''),
  graph = shallowRef()
const qc = computed(() => graph.value?.cleaning)
const stages = { train: '训练', validation: '验证', review: '复核', excluded: '剔除' }
const reasons = {
  jump: '位置突跳',
  out_of_frame: '越界',
  empty: '低信息画面',
  timestamp: '时间逆序',
  decode: '无法解码',
  length: '长度异常',
  frame: '帧校验失败',
  nonfinite: '非有限值',
  duplicate: '重复片段',
  leak: '来源交叉',
}
const splits = computed(() =>
  Object.entries(stages).map(([k, label]) => {
    const after = graph.value?.rows.filter((x) => x.split === k) || []
    const lost = qc.value?.rejected.filter((x) => x.split === k).length || 0
    return [label, after.length + lost, lost, after.length, new Set(after.map((x) => x.sha256)).size]
  }),
)
onMounted(async () => {
  try {
    const get = (q) => request('agent-study', q, null, ctl.signal)
    const s = await get({ id: sessionStorage.getItem('topology-study-id') || '' })
    if (s?.id) {
      run.value = s.id
      graph.value = await get({ id: s.id, part: 'graph' })
    }
  } catch (e) {
    if (!ctl.signal.aborted) err.value = e.message
  }
})
let loading = false
async function refresh() {
  if (loading || !data.value.length) return
  loading = true
  const done = new Set(studio.jobs.scenes?.video?.done || [])
  const pending = data.value.filter((x) => !x.vision && done.has(x.id))
  try {
    for (const x of pending) {
      if (ctl.signal.aborted) return
      const v = await request('scene', { id: x.id }, null, ctl.signal)
      if (!Array.isArray(v.windows) || !v.complete) continue
      const acts = v.windows.filter((w) => w.activity === '操作')
      const overlap = (w, seq) => seq?.some((t) => t.start < w.end && t.end > w.start)
      const a = (w) => overlap(w, v.transcript),
        b = (w) => overlap(w, v.captions)
      const seconds = {}
      let stop = 0
      for (const w of [...v.windows].sort((a, b) => a.start - b.start)) {
        const start = Math.max(stop, w.start),
          end = Math.min(x.duration, w.end)
        if (!(w.start >= 0 && w.end <= x.duration + 0.05 && end > start)) continue
        const k = w.activity || '不确定'
        seconds[k] = (seconds[k] || 0) + end - start
        stop = end
      }
      Object.assign(x, {
        seconds,
        windows: v.windows.length,
        vision: true,
        action: acts.length,
        spoken: acts.filter(a).length,
        captioned: acts.filter(b).length,
        both: acts.filter((w) => a(w) && b(w)).length,
      })
    }
  } catch (e) {
    if (!ctl.signal.aborted) err.value = e.message
  } finally {
    if (pending.length) data.value = data.value.slice()
    loading = false
  }
}
onMounted(async () => {
  try {
    const response = await fetch(root + 'static/corpus-evidence.json', {
      signal: ctl.signal,
      cache: 'no-cache',
    })
    if (!response.ok) throw Error('尚未生成全库覆盖记录')
    const result = await response.json()
    cleaning.value = result.cleaning || {}
    data.value = result.rows
      .filter((x) => clips.value.has(x.id))
      .sort((a, b) => videoNo(a.id).localeCompare(videoNo(b.id), 'zh-CN', { numeric: true }))
    refresh()
  } catch (e) {
    if (!ctl.signal.aborted) err.value = e.message
  }
})
watch(() => studio.jobs.scenes?.video?.done?.length, refresh)
onUnmounted(() => ctl.abort())
const groups = computed(() =>
  ['教学视频', '研究片段'].map((name, i) => {
    const rows = data.value.filter((x) => (clips.value.get(x.id)?.dataset === 'teaching') === (i === 0))
    const sum = (k) => rows.reduce((s, x) => s + x[k], 0)
    const complete = rows.filter((x) => x.vision)
    const total = (k) => complete.reduce((s, x) => s + x[k], 0)
    return {
      name,
      rows,
      counts: [
        rows.length,
        sum('duration') / 3600,
        rows.filter((x) => x.frame).length,
        rows.filter((x) => x.speech).length,
        rows.filter((x) => x.captions).length,
        complete.length,
        total('action'),
      ],
      co: [
        total('both'),
        total('spoken') - total('both'),
        total('captioned') - total('both'),
        total('action') - total('spoken') - total('captioned') + total('both'),
      ],
    }
  }),
)
const modes = ['操作', '准备', '间歇', '讲解', '展示', '无关', '不确定']
const activity = computed(() => ({
  x: modes,
  y: groups.value.map((g) => g.name),
  values: groups.value.map((g) =>
    modes.map((m) => g.rows.reduce((n, r) => n + (r.vision ? r.seconds?.[m] || 0 : 0), 0) / 60),
  ),
}))
const pairs = computed(() => ({
  x: ['双通道', '仅语音', '仅字幕', '均无'],
  y: groups.value.map((g) => g.name),
  values: groups.value.map((g) => g.co),
}))
const quality = computed(() =>
  [
    ['过亮像素', '灰度 ≥ 250', 1],
    ['暗部像素', '灰度 ≤ 5', 2],
  ].map(([title, axis, i]) => ({
    title,
    xlabel: axis + ' 的比例 / %',
    ylabel: '累计视频比例 / %',
    limits: [0, 100],
    lines: groups.value.map((g, j) =>
      series(
        g.name,
        g.rows
          .filter((x) => x.frame)
          .map((x) => x.frame[i] * 100)
          .sort((a, b) => a - b)
          .map((v, k, a) => [v, (100 * (k + 1)) / a.length]),
        j,
      ),
    ),
  })),
)
const selected = computed(() => data.value.filter((r) => videoNo(r.id).includes(filter.value.trim())))
watch(filter, () => (page.value = 1))
const total = computed(() => Math.max(1, Math.ceil(selected.value.length / 10)))
const frameCount = computed(() => data.value.reduce((s, x) => s + (x.frame?.[0] || 0), 0))
const exportRows = () =>
  csv('Weld-RUA-coverage', [
    [
      'video',
      'duration_s',
      'samples',
      'bright',
      'dark',
      'horizontal_gradient',
      'asr',
      'ocr',
      'vision_complete',
      'windows',
      'operation',
      'asr_overlap',
      'ocr_overlap',
      'both',
      ...modes.map((m) => m + '_s'),
    ],
    ...data.value.map((x) => [
      videoNo(x.id),
      x.duration,
      ...(x.frame || ['', '', '', '']),
      x.speech,
      x.captions,
      x.vision,
      x.windows,
      x.action,
      x.spoken,
      x.captioned,
      x.both,
      ...modes.map((m) => (x.vision ? x.seconds?.[m] || 0 : '')),
    ]),
  ])
</script>
<template>
  <p v-if="err" role="status">{{ err }}</p>
  <template v-if="data.length">
    <h2>5.1　视频来源</h2>
    <p>
      本文以焊接教学视频作为连续操作的研究样本。全库按编号读取
      {{ data.length.toLocaleString() }} 条记录，教学原片和研究片段分层统计。每条视频在时长的 5% 至 95%
      之间等距取六帧，共解码 {{ frameCount.toLocaleString() }} 帧。以 192 × 108
      灰度图统计两端亮度占比，比较高光和暗部对画面可见性的影响。该指标描绘曝光分布，不单独决定样本是否入选。
    </p>
    <div class="study-scroll">
      <table class="research-table">
        <caption>
          表 5　视频证据覆盖
        </caption>
        <thead>
          <tr>
            <th>来源</th>
            <th>视频数</th>
            <th>时长 / h</th>
            <th>已抽帧</th>
            <th>有转写</th>
            <th>有字幕</th>
            <th>场景完成</th>
            <th>操作窗</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="g in groups">
            <th>{{ g.name }}</th>
            <td v-for="(n, i) in g.counts">{{ i === 1 ? fmt(n, 2) : n }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <Pane title="曝光分布" name="image-coverage" graphic
      ><Plate :panels="quality" :columns="2" /><template #caption
        >各视频先在帧内计算像素比例，再对抽样帧取均值。曲线按视频等权汇总。</template
      ></Pane
    >
    <Pane
      v-if="data.some((x) => x.vision && x.seconds)"
      title="各类场景的累计时长"
      name="activity-coverage"
      graphic
    >
      <MatrixPlot :chart="activity" :decimals="2" label="时长 / min" />
      <template #caption
        >按场景识别标签汇总已完成解析的视频。各窗按实际秒数加权，重叠部分只计一次。两行分别属于独立的统计层次。“操作”覆盖
        {{ fmt(activity.values[0][0], 2) }} min 教学录像及 {{ fmt(activity.values[1][0], 2) }} min
        研究片段，入选轨迹还须通过表中列出的质量筛选。</template
      >
    </Pane>
    <h2>5.2　多模态证据对齐</h2>
    <p v-if="cleaning.unique">
      按文件 SHA-256 去重后保留
      {{ cleaning.unique }}
      条独立视频。对语音和字幕分别统一字符及空白，校正越过片尾的时间区间，合并同一画面连续出现的相同字幕。保留不同通道的原始来源，清洗稿共
      {{ cleaning.keptText.toLocaleString() }} 条。
    </p>
    <div v-if="cleaning.unique" class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>字符规范化</th>
            <th>时间修正</th>
            <th>合并连续字幕</th>
            <th>删除无效项</th>
            <th>删除重复项</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td v-for="k in ['normalized', 'clipped', 'merged', 'invalid', 'duplicate']">
              {{ cleaning[k] || 0 }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p>
      按片段本地时间轴对齐画面、SenseVoice 转写以及 PP-OCR 字幕。对于场景解析已完成的记录，提取 Qwen3-VL
      标为操作的时间窗。若语音或字幕与操作窗有正长度交集，则该通道提供时间证据。双通道同时出现不代表语义一致。
    </p>
    <Pane title="操作窗的文字覆盖" name="modality-support" graphic
      ><MatrixPlot :chart="pairs" integer label="按文字通道划分的操作窗数" /><template #caption
        >每个操作窗只落入一个单元格。未完成的场景解析不计作无操作。</template
      ></Pane
    >
    <details>
      <summary>原片索引　{{ data.length }} 条</summary>
      <div class="agent-row">
        <input type="search" v-model="filter" placeholder="视频编号" /><button
          @click="page--"
          :disabled="page <= 1"
        >
          上一页</button
        >{{ page }} / {{ total }}<button @click="page++" :disabled="page >= total">下一页</button
        ><button @click="exportRows">导出全库 CSV</button>
      </div>
      <div class="study-scroll">
        <table class="research-table">
          <thead>
            <tr>
              <th>编号</th>
              <th>时长 / s</th>
              <th>过亮 / %</th>
              <th>暗部 / %</th>
              <th>语句</th>
              <th>字幕</th>
              <th>操作窗</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="x in selected.slice((page - 1) * 10, page * 10)">
              <th>
                <a
                  :href="
                    '?clip=' +
                    encodeURIComponent(x.id) +
                    (clips.get(x.id)?.dataset === 'teaching' ? '#teaching' : '#experience')
                  "
                  >{{ videoNo(x.id) }}</a
                >
              </th>
              <td>{{ fmt(x.duration, 1) }}</td>
              <td>{{ x.frame ? fmt(x.frame[1] * 100, 2) : '—' }}</td>
              <td>{{ x.frame ? fmt(x.frame[2] * 100, 2) : '—' }}</td>
              <td>{{ x.speech }}</td>
              <td>{{ x.captions }}</td>
              <td>{{ x.vision ? x.action : '待解析' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </template>
  <p v-else-if="!err">正在加载全库观测…</p>
  <h2>5.3　轨迹样本构建</h2>
  <section v-if="graph">
    <p>
      选择具有交互点时序记录的候选窗，按原片隔离训练和验证。复核及剔除窗口均不参与拟合或计分。下表对应实验
      {{ run }}。
    </p>
    <p v-if="qc">
      检查 {{ qc.total }} 个窗口的时间、帧摘要、来源和坐标。对相邻采样点，若归一化平面上的欧氏距离超过
      0.25，或点落在图像外，则隔离整窗，保留原始观测。共隔离 {{ qc.rejected.length }} 窗。清洗后只用
      {{ qc.train }} 窗重新估计运动状态及训练图，在 {{ qc.validation }} 窗上评价。
    </p>
    <div class="study-scroll">
      <table class="research-table">
        <thead>
          <tr>
            <th>分区</th>
            <th>原始窗</th>
            <th>隔离窗</th>
            <th>保留窗</th>
            <th>保留原片数</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="row in splits">
            <td v-for="v in row">{{ v }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <details v-if="qc?.rejected.length">
      <summary>隔离清单</summary>
      <table class="research-table">
        <thead>
          <tr>
            <th>编号</th>
            <th>原分区</th>
            <th>触发条件</th>
            <th>越界点 / 64</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in qc.rejected">
            <th>{{ r.code }}</th>
            <td>{{ stages[r.split] }}</td>
            <td>{{ r.reasons.map((k) => reasons[k] || k).join('、') }}</td>
            <td>{{ r.outside }}</td>
          </tr>
        </tbody>
      </table>
    </details>
  </section>
</template>
