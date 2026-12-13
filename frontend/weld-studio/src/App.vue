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
import { studio, submit, load, poll, url, recent, downloadJson, videoNo } from './research.js'
import { compareVideo } from './videoNumbers.js'
import Video from './Video.vue'
import Patterns from './Patterns.vue'
const Learning = defineAsyncComponent(() => import('./Learning.vue'))
const Training = defineAsyncComponent(() => import('./Training.vue'))
const Dataset = defineAsyncComponent(() => import('./Dataset.vue'))
const Motion = defineAsyncComponent(() => import('./Motion.vue'))
import StudyMethods from './StudyMethods.vue'
import { sections } from './methodBank.js'
import StudySummary from './StudySummary.vue'
import './article.css'
const Evaluation = defineAsyncComponent(() => import('./Evaluation.vue'))
const introductions = ['perception', 'discovery', 'generation']
const chapterNumbers = ['III', 'IV', 'V']

const modules = [
  {
    short: '行为识别',
    title: '基于多模态时序感知的操作行为识别方法',
    steps: [
      ['recognition', '多模态操作片段定位', Motion],
      ['trajectory', '运枪轨迹时序提取', Motion],
      ['techniques', '操作手法模式识别', Motion],
    ],
  },
  {
    short: '经验表征',
    title: '基于情境关系挖掘的操作经验表征方法',
    steps: [
      ['detect', '操作行为特征分解'],
      ['patterns', '情境关联规律发现'],
      ['net', '操作经验知识图谱构建'],
    ],
  },
  {
    short: '动作生成',
    title: '基于经验关系嵌入的连续动作生成方法',
    steps: [
      ['encoding', '操作经验图结构编码', Learning],
      ['training', 'Fast-RUA 策略学习', Training],
      ['learning', '连续运动轨迹解码', Learning],
    ],
  },
]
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
const hash = ref(location.hash.slice(1).split('/')[0] || 'overview')
const route = computed(() => (hash.value === 'timeline' ? 'experience' : hash.value))
const stepId = computed(() => aliases[route.value] || route.value)
const chapterIndex = computed(() =>
  chapters.value.findIndex((c) => c.steps.some((p) => p[0] === stepId.value)),
)
const isExperiment = computed(() => route.value === 'results')
const introIndex = computed(() => introductions.indexOf(route.value))
const about = computed(
  () =>
    route.value === 'overview' || (introIndex.value >= 0 && introIndex.value < chapters.value.length),
)
const moduleSteps = computed(() => chapters.value[introIndex.value]?.steps)
const chapter = computed(() => chapters.value[Math.max(0, chapterIndex.value)])
const stepIndex = computed(() =>
  Math.max(
    0,
    chapter.value.steps.findIndex((p) => p[0] === stepId.value),
  ),
)
const library = computed(() => ['experience', 'teaching'].includes(route.value))
const datasetPage = computed(() => route.value === 'dataset')
const page = computed(() =>
  about.value
    ? [route.value, sections[route.value][0]]
    : datasetPage.value
      ? ['dataset', '数据集', Dataset]
      : isExperiment.value
        ? ['results', '实验结果', Evaluation]
        : library.value
          ? [route.value, '视频资料']
          : chapter.value.steps[stepIndex.value],
)
const topic = computed(() => page.value[0])
const method = computed(() => sections[topic.value])
const number = computed(
  () =>
    ({ overview: 'I', dataset: 'II', results: 'VI' })[topic.value] ||
    (about.value
      ? chapterNumbers[introIndex.value]
      : chapterNumbers[Math.max(0, chapterIndex.value)] + '.' + (stepIndex.value + 1)),
)
const heading = computed(
  () => method.value?.[0] || (topic.value === 'teaching' ? '教学视频' : '研究片段'),
)
const chapterActive = (i) => introIndex.value === i || chapterIndex.value === i
const anchor = ref(location.hash.split('/')[1] || 'method')
function jump(part) {
  part = part === 'method' ? 'method' : 'analysis'
  anchor.value = part
  const item = part === 'analysis' ? document.getElementById('analysis') : null
  if (item) item.scrollIntoView({ block: 'start' })
  else position()
}
function syncAnchor() {
  nextTick(() => jump(location.hash.split('/')[1] || 'method'))
}
function position() {
  window.scrollTo({ top: 0, behavior: 'instant' })
  document.querySelector('main')?.scrollTo(0, 0)
}
function go() {
  err.value = ''
  drawer.value = false
  hash.value = location.hash.slice(1).split('/')[0] || 'overview'
  syncAnchor()
}
watch(heading, (item) => (document.title = item + ' · Weld-RUA'), { immediate: true })
const err = ref(''),
  uploading = ref(''),
  submitted = ref(false),
  files = ref([]),
  drawer = ref(false)
const report = computed(() => studio.report)
const locked = computed(() => !!studio.busy || !!uploading.value || submitted.value)
const teaching = computed(() => studio.overview?.clips.filter((c) => c.dataset === 'teaching') || [])
const isTeaching = computed(() => teaching.value.some((r) => r.id === studio.clip))
const initialLink = new URLSearchParams(location.search)
const lastClip = { teaching: '', experience: '' }
watch(
  () => studio.clip,
  (id) => {
    if (id) lastClip[isTeaching.value ? 'teaching' : 'experience'] = id
  },
)
watch([hash, () => studio.overview], ([route, data], [, prior]) => {
  if (!data) return
  if (!prior) {
    const uid = initialLink.get('clip')
    const number = initialLink.get('video')
    const item = data.clips.find((c) => c.id === uid || (number && videoNo(c.id) === number))
    if (item && datasetPage.value) studio.clip = item.id
    if (item && !library.value && chapterIndex.value === 0) {
      studio.motionId = item.id
      studio.motionIndex = -1
    }
    if (item && library.value && (item.dataset === 'teaching') === (route === 'teaching')) {
      studio.clip = item.id
      return
    }
  }
  if (!['teaching', 'experience'].includes(route)) return
  const rows = data.clips.filter((r) => (r.dataset === 'teaching') === (route === 'teaching'))
  if (!rows.length || (prior && rows.some((r) => r.id === studio.clip))) return
  const saved = localStorage.getItem('weld-video-' + route)
  const numbered = rows.map((r) => ({ id: r.id, number: videoNo(r.id) })).sort(compareVideo)
  studio.clip =
    rows.find((r) => r.id === lastClip[route])?.id ||
    numbered.find((r) => r.number === saved)?.id ||
    numbered[0].id
})
const formatId = (id) => new Date(Number(id.slice(4)) / 1e6).toLocaleString('zh-CN', { hour12: false })
let timer
async function run() {
  if (submitted.value || studio.busy) return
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
      uploading.value = `导入 ${i + 1} / ${batch.length}`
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
    await poll()
    timer = setInterval(poll, 1100)
    syncAnchor()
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
      <a class="wordmark" href="#overview"
        ><svg class="brand-icon" viewBox="0 0 32 32" aria-hidden="true">
          <rect width="32" height="32" rx="5" fill="#0867ad" />
          <path
            d="M4 17h5l3-9 5 16 4-13 2 6h5"
            stroke="white"
            fill="none"
            stroke-width="2.2"
            stroke-linejoin="round"
          /></svg
        >Weld<span>-RUA</span></a
      >
      <nav aria-label="研究模块">
        <a href="#overview" :aria-current="topic === 'overview' ? 'page' : null">研究概述</a>
        <a href="#dataset" :aria-current="datasetPage ? 'page' : null">数据集</a>
        <a
          v-for="(ch, i) in chapters"
          :key="ch.short"
          :href="'#' + introductions[i]"
          :aria-current="chapterActive(i) ? 'page' : null"
          >{{ ch.short }}</a
        >
        <a href="#results" :aria-current="isExperiment ? 'page' : null">实验结果</a>
      </nav>
      <a class="trace-access" href="#teaching">视频资料库</a>
      <button class="hamburger textbtn" :aria-expanded="drawer" @click="drawer = !drawer">
        {{ drawer ? '关闭' : '研究目录' }}
      </button>
    </div>
  </header>
  <div class="wrap paper">
    <aside :class="{ open: drawer }">
      <div class="toc">
        <div class="contents">
          <svg
            width="18"
            height="18"
            viewBox="0 0 20 20"
            fill="none"
            stroke="currentColor"
            stroke-width="1.5"
            aria-hidden="true"
          >
            <rect x="2" y="3" width="16" height="14" rx="1" />
            <path d="M7 3v14M10 7h5m-5 3h5m-5 3h3" /></svg
          >研究目录
        </div>
        <nav aria-label="研究目录">
          <a
            class="experiment-entry"
            href="#overview"
            :aria-current="topic === 'overview' ? 'page' : null"
            ><b>I</b>研究概述</a
          >
          <a class="experiment-entry" href="#dataset" :aria-current="datasetPage ? 'page' : null"
            ><b>II</b>数据集构建</a
          >
          <div v-for="(ch, i) in chapters" :key="ch.title" class="tocgroup">
            <a
              class="method-title"
              :href="'#' + introductions[i]"
              :aria-current="introIndex === i ? 'page' : null"
              @click="drawer = false"
              ><b>{{ chapterNumbers[i] }}</b
              >{{ sections[introductions[i]][0] }}</a
            >
            <a
              class="method-step"
              v-for="([id], j) in ch.steps"
              :href="'#' + id"
              :key="id"
              @click="drawer = false"
              :aria-current="stepId === id ? 'step' : null"
              ><span>{{ chapterNumbers[i] }}.{{ j + 1 }}</span
              >{{ sections[id][0] }}</a
            >
          </div>
          <a class="experiment-entry" href="#results" :aria-current="isExperiment ? 'page' : null"
            ><b>VI</b>实验结果</a
          >
        </nav>
      </div>
    </aside>
    <main :class="{ article: !library }" :data-topic="topic">
      <p v-if="err || studio.modelError || recent?.error" class="error" role="alert">
        {{ err || studio.modelError || recent?.error }}
        <button v-if="recent?.error" class="textbtn" @click="recent = null">关闭</button>
      </p>
      <template v-if="studio.overview">
        <div class="step-head">
          <h1>
            <span v-if="!library">{{ number }}</span
            >{{ heading }}
          </h1>
          <nav v-if="method" class="local-links" aria-label="页内定位">
            <a
              v-for="[id, text] of [
                ['method', '方法原理'],
                ['analysis', '结果分析'],
              ]"
              :key="id"
              :href="'#' + topic + '/' + id"
              :aria-current="anchor === id ? 'location' : null"
              @click="jump(id)"
              >{{ text }}</a
            >
          </nav>
        </div>
        <StudyMethods v-if="method" :id="topic" :number="number" :steps="moduleSteps" />
        <section id="analysis" class="analysis">
          <template v-if="method">
            <h2 class="study-heading">
              <span>02</span> 结果分析 <small>Results &amp; Analysis</small>
            </h2>
            <p class="protocol"><b>评估设置</b>{{ method[7] }}</p>
            <StudySummary :topic="topic" :steps="moduleSteps" />
          </template>
          <div v-if="library || datasetPage || topic === 'recognition'" class="step-head result-head">
            <b v-if="datasetPage">样本浏览</b>
            <template v-if="library && !isTeaching">
              <button class="textbtn" :disabled="locked" @click="$refs.videos.click()">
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
            </template>
            <div v-if="datasetPage" id="dataset-tools"></div>
            <nav v-if="library || topic === 'recognition'" class="views" aria-label="数据来源">
              <a href="#recognition" :aria-current="!library ? 'page' : null">识别结果</a>
              <a
                v-if="studio.overview.clips.length > teaching.length"
                href="#experience"
                :aria-current="library && !isTeaching ? 'page' : null"
                >研究片段</a
              >
              <a
                v-if="teaching.length"
                href="#teaching"
                :aria-current="library && isTeaching ? 'page' : null"
                >焊接教学</a
              >
            </nav>
          </div>
          <template v-if="!page[2] && !about">
            <template v-if="studio.overview">
              <div v-if="['net', 'patterns'].includes(stepId)" class="controls jobs">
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
              <details v-if="files.length" :open="files.some((x) => x.error)">
                <summary>本次导入 · {{ files.length }} 个文件</summary>
                <div v-for="(f, i) in files" :key="i">
                  {{ f.id ? videoNo(f.id) : i + 1 }}　{{
                    f.error || (f.duplicate ? '复用已有记录' : '已接收')
                  }}
                </div>
              </details>
              <p v-if="!library && report?.warning" class="notice">{{ report.warning }}</p>
              <span v-if="!library && report?.stale && !locked" class="source"
                >输入有更新，当前显示上次分析结果。</span
              >

              <Video
                v-if="studio.overview.clips.length && (library || stepId === 'detect')"
                :key="stepId === 'detect' ? stepId : route"
                :tracking="stepId === 'detect'"
              />
              <Patterns
                v-if="['patterns', 'net'].includes(stepId) && report"
                :part="stepId"
                :report="report"
                :key="report.id"
                @seek="seek"
              />
              <p v-else-if="['patterns', 'net'].includes(stepId) && !report && !studio.busy">
                暂无已完成的分析记录。
              </p>
            </template>
          </template>
          <component
            v-else-if="page[2] && (isExperiment || datasetPage || studio.history || page[2] === Motion)"
            :is="page[2]"
            :key="page[2] === Motion ? 'motion' : page[0]"
            v-bind="
              isExperiment || datasetPage
                ? {}
                : page[2] === Learning
                  ? { page: topic }
                  : { page: topic, title: page[1] }
            "
          />
          <p v-else-if="!about && !err" role="status">读取训练记录…</p>
        </section>
      </template>
      <p v-else-if="!err" role="status">读取研究数据…</p>
    </main>
  </div>
</template>
