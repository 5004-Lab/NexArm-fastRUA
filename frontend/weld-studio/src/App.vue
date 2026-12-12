<script setup>
import {
  ref,
  computed,
  onMounted,
  onBeforeUnmount,
  onErrorCaptured,
  defineAsyncComponent,
  nextTick,
  watch,
} from 'vue'
import { studio, fmt, submit, load, poll, url, recent, downloadJson, jobLabels } from './research.js'
import Video from './Video.vue'
import Patterns from './Patterns.vue'
import Process from './Process.vue'
const Pilot = defineAsyncComponent(() => import('./Pilot.vue'))
const Learning = defineAsyncComponent(() => import('./Learning.vue'))
const Training = defineAsyncComponent(() => import('./Training.vue'))
const Transfer = defineAsyncComponent(() => import('./Transfer.vue'))
const Experiments = defineAsyncComponent(() => import('./Experiments.vue'))
const Legacy = defineAsyncComponent(() => import('./Legacy.vue'))

const modules = [
  {
    short: '经验表征',
    title: '基于时序模式发现的操作经验表征方法',
    goal: '识别跨情境重复出现的焊工操作模式',
    problem: '动作边界模糊，遮挡和反光干扰观测',
    input: '焊接画面、原声讲解、时间戳',
    output: '动作基元、时序特征、操作经验图谱',
    steps: [
      ['experience', '操作事件时序定位'],
      ['detect', '运动轨迹分解'],
      ['net', '操作经验图谱构建'],
    ],
  },
  {
    short: '轨迹生成',
    title: '基于关系图嵌入的连续轨迹生成方法',
    goal: '将操作经验转化为连续的位姿序列',
    problem: '相同操作在不同阶段的幅度和节奏不同',
    input: '经验关系、工件图像、任务指令',
    output: '轨迹控制点、动作时长、局部参考轨迹',
    steps: [
      ['encoding', '操作经验关系编码', Learning],
      ['training', 'Fast-RUA 联合微调', Training],
      ['learning', '连续轨迹样条解码', Learning],
    ],
  },
  {
    short: '技能迁移',
    title: '基于残差强化学习的操作技能迁移方法',
    goal: '在目标工件上复现示范中的动作特征',
    problem: '工件形状和运动响应差异引起轨迹偏移',
    input: '参考轨迹、工件几何、运动状态',
    output: '残差策略、运动补偿量、三维轨迹',
    steps: [
      ['transfer', '工件坐标重定向', Transfer],
      ['residual', '残差策略优化', Training],
      ['execution', '三维轨迹误差分析', Transfer],
    ],
  },
]
const experiments = computed(() => [
  ...(studio.overview?.legacy ? [['results', '视频轨迹预测', Legacy]] : []),
  ['experiments', '留出工况评估', Experiments],
  ['comparison', '策略对照', Experiments],
  ['pilotResults', '小样本评估', Pilot],
])
const chapters = computed(() => modules.slice(0, studio.overview?.research ? 3 : 1))
const aliases = {
  teaching: 'experience',
  timeline: 'experience',
  decompose: 'detect',
  patterns: 'net',
  pairs: 'encoding',
  workpiece: 'encoding',
  decode: 'learning',
  prediction: 'learning',
  mapping: 'transfer',
  policy: 'execution',
  target: 'transfer',
}
const hash = ref(location.hash.slice(1) || 'experience')
const route = computed(() => aliases[hash.value] || hash.value)
const stepId = computed(() => (route.value === 'pilot' ? 'training' : route.value))
const chapterIndex = computed(() =>
  chapters.value.findIndex((c) => c.steps.some((p) => p[0] === stepId.value)),
)
const isExperiment = computed(
  () => studio.overview?.research && experiments.value.some((p) => p[0] === route.value),
)
const chapter = computed(() => chapters.value[Math.max(0, chapterIndex.value)])
const stepIndex = computed(() =>
  Math.max(
    0,
    chapter.value.steps.findIndex((p) => p[0] === stepId.value),
  ),
)
const page = computed(() =>
  isExperiment.value
    ? experiments.value.find((p) => p[0] === route.value)
    : route.value === 'pilot' && chapterIndex.value === 1
      ? ['pilot', '小样本训练', Pilot]
      : chapter.value.steps[stepIndex.value],
)
const linkToJob = computed(
  () =>
    ({
      train: 'training',
      ppo: 'residual',
      pilot: 'pilot',
      generate: 'learning',
      discover: 'experience',
      extract: 'experience',
    })[job.value?.job],
)
const isVideoJob = computed(() => linkToJob.value === 'experience')
function position() {
  window.scrollTo({ top: 0, behavior: 'instant' })
}
function go() {
  err.value = ''
  drawer.value = false
  hash.value = location.hash.slice(1) || 'experience'
  nextTick(position)
}
watch(page, (item) => (document.title = item[1] + ' · Weld-RUA'), { immediate: true })
const stages = {
  prepare: '读取素材',
  screen: '筛选片段',
  track: '跟踪与分段',
  interpret: '模型解读',
  cluster: '发现重复动作',
  graph: '更新图谱',
}
const err = ref(''),
  uploading = ref(''),
  submitted = ref(false),
  files = ref([]),
  drawer = ref(false)
const report = computed(() => studio.report)
const job = computed(() => studio.busy)
const locked = computed(() => !!job.value || !!uploading.value || submitted.value)
const counts = computed(() => report.value?.counts)
const teaching = computed(() => studio.overview?.clips.filter((c) => c.dataset === 'teaching') || [])
const isTeaching = computed(() => teaching.value.some((r) => r.id === studio.clip))
const teachingStats = computed(() => {
  const rows = teaching.value
  const video = new Set(studio.jobs.scenes?.video?.done || [])
  const audio = new Set(studio.jobs.scenes?.audio?.done || [])
  const captions = new Set(studio.jobs.scenes?.subtitles?.done || [])
  return [
    ['教学原片', rows.length],
    ['主题分类', new Set(rows.map((r) => r.folder.split('/')[0])).size],
    ['总时长 / h', fmt(rows.reduce((s, r) => s + r.end, 0) / 3600, 2)],
    ['画面已解析', rows.filter((r) => video.has(r.id)).length],
    ['音轨已处理', rows.filter((r) => audio.has(r.id)).length],
    ['字幕已扫描', rows.filter((r) => captions.has(r.id)).length],
  ]
})
const lastClip = { teaching: '', experience: '' }
watch(
  () => studio.clip,
  (id) => {
    if (id) lastClip[isTeaching.value ? 'teaching' : 'experience'] = id
  },
)
watch([hash, () => studio.overview], ([route, data]) => {
  if (!data || !['teaching', 'experience'].includes(route)) return
  const rows = data.clips.filter((r) => (r.dataset === 'teaching') === (route === 'teaching'))
  if (rows.length && !rows.some((r) => r.id === studio.clip)) {
    studio.clip = rows.find((r) => r.id === lastClip[route])?.id || rows[0].id
  }
})
const formatId = (id) => new Date(Number(id.slice(4)) / 1e6).toLocaleString('zh-CN', { hour12: false })
let timer
async function run() {
  if (submitted.value || job.value) return
  submitted.value = true
  try {
    err.value = ''
    recent.value = null
    await submit({ job: 'discover' })
  } catch (e) {
    err.value = e.message
  } finally {
    submitted.value = false
  }
}
async function upload(e) {
  const batch = Array.from(e.target.files)
  e.target.value = ''
  if (!batch.length || locked.value) return
  files.value = []
  err.value = ''
  let first = ''
  try {
    for (const [i, file] of batch.entries()) {
      uploading.value = `导入 ${i + 1} / ${batch.length} · ${file.name}`
      try {
        const res = await fetch(url('upload', { name: file.name }), {
          method: 'POST',
          headers: { 'X-Weld-Key': studio.overview.key, 'Content-Type': 'application/octet-stream' },
          body: file,
        })
        const x = await res.json()
        if (!res.ok) throw Error(x.error || '导入失败')
        files.value.push(x)
        first ||= x.id
      } catch (ex) {
        files.value.push({ file: file.name, error: ex.message })
      }
    }
    if (first) {
      await load()
      studio.clip = first
      location.hash = isTeaching.value ? 'teaching' : 'experience'
      await run()
    }
  } catch (ex) {
    err.value = ex.message
  } finally {
    uploading.value = ''
  }
}
async function boot() {
  try {
    await load()
    const id = new URLSearchParams(location.search).get('clip')
    const item = studio.overview.clips.find((r) => r.id === id)
    if (item && (item.dataset === 'teaching') === (hash.value === 'teaching')) studio.clip = id
    await poll()
    timer = setInterval(poll, 1100)
    await nextTick()
    position()
  } catch (e) {
    err.value = e.message
  }
}
function seek(id, time) {
  studio.clip = id
  studio.seek = { id, time }
  location.hash = isTeaching.value ? 'teaching' : 'experience'
}
onMounted(() => {
  window.addEventListener('hashchange', go)
  boot()
})
onBeforeUnmount(() => {
  clearInterval(timer)
  window.removeEventListener('hashchange', go)
})
onErrorCaptured((e) => {
  err.value = e.message
  console.error(e)
  return false
})
</script>
<template>
  <header class="masthead">
    <div class="wrap headrow">
      <a class="wordmark" href="#experience">Weld<span>-RUA</span></a>
      <nav aria-label="研究模块">
        <a
          v-for="ch in chapters"
          :key="ch.short"
          :href="'#' + ch.steps[0][0]"
          :aria-current="!isExperiment && chapter === ch ? 'page' : null"
          >{{ ch.short }}</a
        >
        <a
          v-if="studio.overview?.research"
          :href="'#' + experiments[0][0]"
          :aria-current="isExperiment ? 'page' : null"
          >实验结果</a
        >
      </nav>
      <a
        v-if="studio.overview?.research"
        class="trace-access"
        :href="job && !isVideoJob ? '#' + linkToJob : '#pilot'"
        >{{ job && !isVideoJob ? '训练进行中' : '训练追踪' }}</a
      >
      <button class="hamburger textbtn" :aria-expanded="drawer" @click="drawer = !drawer">
        {{ drawer ? '关闭' : '研究目录' }}
      </button>
    </div>
  </header>
  <div class="wrap paper">
    <aside :class="{ open: drawer }">
      <div class="toc">
        <div class="contents">研究目录</div>
        <nav aria-label="研究目录">
          <div v-for="(ch, i) in chapters" :key="ch.title" class="tocgroup">
            <a class="method-title" :href="'#' + ch.steps[0][0]" @click="drawer = false"
              ><b>{{ i + 1 }}</b
              >{{ ch.title }}</a
            >
            <a
              class="method-step"
              v-for="([id, label], j) in ch.steps"
              :href="'#' + id"
              :key="id"
              @click="drawer = false"
              :aria-current="stepId === id ? 'step' : null"
              ><span>{{ i + 1 }}.{{ j + 1 }}</span
              >{{ label }}</a
            >
          </div>
          <a
            class="experiment-entry"
            v-if="studio.overview?.research"
            :href="'#' + experiments[0][0]"
            :aria-current="isExperiment ? 'page' : null"
            @click="drawer = false"
            >实验结果</a
          >
        </nav>
      </div>
    </aside>
    <main>
      <p v-if="err || studio.modelError || recent?.error" class="error" role="alert">
        {{ err || studio.modelError || recent?.error }}
        <button v-if="recent?.error" class="textbtn" @click="recent = null">关闭</button>
      </p>
      <div v-if="job && (page[2] ? page[0] !== linkToJob : !isVideoJob)" class="notice" role="status">
        <a :href="'#' + linkToJob">{{ jobLabels[job.job] }}进行中</a>
      </div>

      <template v-if="studio.overview">
        <template v-if="isExperiment">
          <h1>实验结果</h1>
          <nav class="views" aria-label="实验类型">
            <a
              v-for="[id, label] in experiments"
              :key="id"
              :href="'#' + id"
              :aria-current="page[0] === id ? 'page' : null"
              >{{ label }}</a
            >
          </nav>
        </template>
        <template v-else>
          <h1>{{ chapter.title }}</h1>
          <Process
            v-if="stepIndex === 0"
            :goal="chapter.goal"
            :problem="chapter.problem"
            :input="chapter.input"
            :output="chapter.output"
          />
          <div class="step-head">
            <h2>
              <span>{{ Math.max(0, chapterIndex) + 1 }}.{{ stepIndex + 1 }}</span
              >{{ chapter.steps[stepIndex][1] }}
            </h2>
            <nav v-if="stepId === 'experience' && teaching.length" class="views" aria-label="数据来源">
              <a
                v-if="studio.overview.clips.length > teaching.length"
                href="#experience"
                :aria-current="!isTeaching ? 'page' : null"
                >研究片段 · {{ studio.overview.clips.length - teaching.length }}</a
              >
              <a href="#teaching" :aria-current="isTeaching ? 'page' : null"
                >焊接教学 · {{ teaching.length }}</a
              >
            </nav>
            <nav v-if="stepId === 'training'" class="views" aria-label="训练规模">
              <a href="#training" :aria-current="page[0] === 'training' ? 'page' : null">联合训练</a>
              <a href="#pilot" :aria-current="page[0] === 'pilot' ? 'page' : null">小样本训练</a>
            </nav>
          </div>
        </template>
        <template v-if="!page[2]">
          <div v-if="isTeaching && stepIndex === 0" class="stats">
            <div v-for="[label, value] in teachingStats" :key="label">
              <span>{{ label }}</span
              ><b>{{ value }}</b>
            </div>
          </div>
          <div v-else-if="counts && stepIndex === 0" class="stats">
            <div
              v-for="[k, label] in [
                ['candidates', '分析片段'],
                ['decoded', '时段解读'],
                ['accepted', '有效轨迹'],
                ['segments', '动作基元'],
                ['patterns', '候选模式'],
              ]"
              :key="k"
            >
              <span>{{ label }}</span
              ><b>{{ counts[k] }}</b>
            </div>
          </div>

          <template v-if="studio.overview">
            <div v-if="stepIndex === 2 || (stepIndex === 0 && !isTeaching)" class="controls jobs">
              <button
                v-if="stepIndex === 0"
                class="primary"
                :disabled="locked"
                @click="$refs.videos.click()"
              >
                批量导入并分析
              </button>
              <input
                type="file"
                ref="videos"
                multiple
                hidden
                accept="video/*,.mkv,.mov,.avi"
                @change="upload"
              />
              <button :disabled="locked || !studio.overview.clips.length" @click="run">
                更新经验库
              </button>
              <label v-if="report"
                >图谱版本<select
                  :disabled="locked"
                  aria-label="图谱版本"
                  :value="report.id"
                  @change="load($event.target.value).catch((e) => (err = e.message))"
                >
                  <option v-for="(id, i) in report.versions" :key="id" :value="id">
                    {{ i === 0 ? '最新 · ' : '' }}{{ formatId(id) }}
                  </option>
                </select></label
              >
              <button v-if="report" class="textbtn" @click="downloadJson(report.id, report)">
                导出记录
              </button>
            </div>
            <div role="status" v-if="uploading || isVideoJob" class="notice">
              <span v-if="uploading">{{ uploading }}</span>
              <template v-else
                ><b>{{ stages[job.stage] || '启动分析' }}</b>
                <progress v-if="job.total" :value="job.step || 0" :max="job.total"></progress>
                <span v-if="job.total">{{ job.step || 0 }} / {{ job.total }} 段</span>
                <span v-if="['track', 'interpret'].includes(job.stage)"
                  >{{ fmt(job.second || 0, 1) }} s</span
                >
              </template>
            </div>
            <details v-if="files.length" :open="files.some((x) => x.error)">
              <summary>本次导入 · {{ files.length }} 个文件</summary>
              <div v-for="(f, i) in files" :key="i">
                {{ f.file }}　{{ f.error || (f.duplicate ? '复用已有记录' : '已接收') }}
              </div>
            </details>
            <p v-if="report?.warning" class="notice">{{ report.warning }}</p>
            <span v-if="report?.stale && !locked" class="source"
              >输入有更新，当前显示上次分析结果。</span
            >

            <Video v-if="studio.overview.clips.length && stepIndex < 2" :tracking="stepIndex === 1" />
            <Patterns v-if="stepIndex === 2 && report" :report="report" :key="report.id" @seek="seek" />
            <p v-else-if="stepIndex === 2 && !report && !job">暂无已完成的分析记录。</p>
          </template>
        </template>
        <component
          v-else-if="studio.history"
          :is="page[2]"
          :key="page[0]"
          :page="page[0]"
          :title="page[1]"
        />
        <p v-else-if="!err" role="status">读取训练记录…</p>
      </template>
      <p v-else-if="!err" role="status">读取研究数据…</p>
    </main>
  </div>
</template>
