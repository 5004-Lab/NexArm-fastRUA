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
const Learning = defineAsyncComponent(() => import('./Learning.vue'))
const Training = defineAsyncComponent(() => import('./Training.vue'))
const Motion = defineAsyncComponent(() => import('./Motion.vue'))
const Legacy = defineAsyncComponent(() => import('./Legacy.vue'))

const modules = [
  {
    short: '行为识别',
    title: '基于多模态时序感知的操作行为识别方法',
    goal: '识别直线形、锯齿形、月牙形和三角运条',
    problem: '弧光遮挡、镜头运动和手法切换',
    input: '教学视频、原声讲解、画面字幕',
    output: '带时间戳的手法、二维轨迹、四项运动特征',
    steps: [
      ['recognition', '多模态操作片段定位', Motion],
      ['trajectory', '运枪轨迹时序提取', Motion],
      ['techniques', '操作手法模式识别', Motion],
    ],
  },
  {
    short: '经验表征',
    title: '基于情境关系挖掘的操作经验表征方法',
    goal: '归纳跨示范重复出现的操作规律',
    problem: '同一手法在不同情境下的节奏和幅度不同',
    input: '操作情境、时序特征、专家讲解',
    output: '候选行为模式、操作经验知识图谱',
    steps: [
      ['detect', '操作行为特征分解'],
      ['patterns', '情境关联规律发现'],
      ['net', '操作经验知识图谱构建'],
    ],
  },
  {
    short: '动作生成',
    title: '基于经验关系嵌入的连续动作生成方法',
    goal: '根据工件和指令生成连续动作',
    problem: '抽象的操作经验难以转化为连续运动',
    input: '经验关系、工件图像、任务指令',
    output: '轨迹控制点、动作时长、局部参考轨迹',
    steps: [
      ['encoding', '操作经验图结构编码', Learning],
      ['training', 'Fast-RUA 策略学习', Training],
      ['learning', '连续运动轨迹解码', Learning],
    ],
  },
]
const experiments = computed(() =>
  studio.overview?.legacy ? [['results', '视频轨迹预测', Legacy]] : [],
)
const chapters = computed(() => modules.slice(0, studio.overview?.research ? 3 : 2))
const aliases = {
  teaching: 'recognition',
  experience: 'recognition',
  timeline: 'experience',
  decompose: 'detect',
  pairs: 'encoding',
  workpiece: 'encoding',
  decode: 'learning',
  prediction: 'learning',
  pilot: 'training',
}
const hash = ref(location.hash.slice(1) || 'recognition')
const route = computed(() => (hash.value === 'timeline' ? 'experience' : hash.value))
const stepId = computed(() => aliases[route.value] || route.value)
const chapterIndex = computed(() =>
  chapters.value.findIndex((c) => c.steps.some((p) => p[0] === stepId.value)),
)
const isExperiment = computed(() => experiments.value.some((p) => p[0] === route.value))
const chapter = computed(() => chapters.value[Math.max(0, chapterIndex.value)])
const stepIndex = computed(() =>
  Math.max(
    0,
    chapter.value.steps.findIndex((p) => p[0] === stepId.value),
  ),
)
const library = computed(() => ['experience', 'teaching'].includes(route.value))
const page = computed(() =>
  isExperiment.value
    ? experiments.value.find((p) => p[0] === route.value)
    : library.value
      ? [route.value, '视频资料']
      : chapter.value.steps[stepIndex.value],
)
const linkToJob = computed(
  () =>
    ({
      train: 'training',
      recognize: 'recognition',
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
  hash.value = location.hash.slice(1) || 'recognition'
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
    if (item && !library.value && chapterIndex.value === 0) {
      studio.motionId = id
      studio.motionIndex = -1
    }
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
      <a class="wordmark" href="#recognition">Weld<span>-RUA</span></a>
      <nav aria-label="研究模块">
        <a
          v-for="ch in chapters"
          :key="ch.short"
          :href="'#' + ch.steps[0][0]"
          :aria-current="!isExperiment && chapter === ch ? 'page' : null"
          >{{ ch.short }}</a
        >
        <a
          v-if="experiments.length"
          :href="'#' + experiments[0][0]"
          :aria-current="isExperiment ? 'page' : null"
          >实验结果</a
        >
      </nav>
      <a
        v-if="studio.overview?.research"
        class="trace-access"
        :href="job && !isVideoJob && job.job !== 'recognize' ? '#' + linkToJob : '#training'"
        >{{ job && !isVideoJob && job.job !== 'recognize' ? '训练进行中' : '训练追踪' }}</a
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
            v-if="experiments.length"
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
      <div
        v-if="
          job &&
          linkToJob &&
          (page[2]
            ? page[0] !== linkToJob && !(page[2] === Motion && job.job === 'recognize')
            : !isVideoJob)
        "
        class="notice"
        role="status"
      >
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
            <nav v-if="chapter === modules[0] && stepIndex === 0" class="views" aria-label="数据来源">
              <a href="#recognition" :aria-current="!library ? 'page' : null">识别结果</a>
              <a
                v-if="studio.overview.clips.length > teaching.length"
                href="#experience"
                :aria-current="library && !isTeaching ? 'page' : null"
                >研究片段 · {{ studio.overview.clips.length - teaching.length }}</a
              >
              <a
                v-if="teaching.length"
                href="#teaching"
                :aria-current="library && isTeaching ? 'page' : null"
                >焊接教学 · {{ teaching.length }}</a
              >
            </nav>
          </div>
        </template>
        <template v-if="!page[2]">
          <div v-if="library && isTeaching" class="stats">
            <div v-for="[label, value] in teachingStats" :key="label">
              <span>{{ label }}</span
              ><b>{{ value }}</b>
            </div>
          </div>
          <div v-else-if="counts && (library || stepId === 'patterns')" class="stats">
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
            <div
              v-if="['net', 'patterns'].includes(stepId) || (library && !isTeaching)"
              class="controls jobs"
            >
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

            <Video
              v-if="studio.overview.clips.length && (library || stepId === 'detect')"
              :tracking="stepId === 'detect'"
            />
            <Patterns
              v-if="['patterns', 'net'].includes(stepId) && report"
              :part="stepId"
              :report="report"
              :key="report.id"
              @seek="seek"
            />
            <p v-else-if="['patterns', 'net'].includes(stepId) && !report && !job">
              暂无已完成的分析记录。
            </p>
          </template>
        </template>
        <component
          v-else-if="studio.history || page[2] === Motion"
          :is="page[2]"
          :key="page[2] === Motion ? 'motion' : page[0]"
          :page="page[0]"
          :title="page[1]"
        />
        <p v-else-if="!err" role="status">读取训练记录…</p>
      </template>
      <p v-else-if="!err" role="status">读取研究数据…</p>
    </main>
  </div>
</template>
