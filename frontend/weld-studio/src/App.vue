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
import { studio, load, poll, recent, videoNo, url } from './research.js'
import { compareVideo } from './videoNumbers.js'
import Video from './Video.vue'
const AgentStudy = defineAsyncComponent(() => import('./AgentStudy.vue'))
const Literature = defineAsyncComponent(() => import('./Literature.vue'))
import StudyMethods from './StudyMethods.vue'
import { sections } from './methodBank.js'
import './article.css'
const introductions = ['perception', 'discovery', 'generation']
const chapterNumbers = ['IV', 'V', 'VI']

const modules = [
  ['显式提取', 'recognition', 'trajectory', 'techniques'],
  ['经验图谱', 'detect', 'patterns', 'net'],
  ['快慢解码', 'encoding', 'training', 'learning'],
].map(([short, ...ids], i) => ({
  short,
  title: sections[introductions[i]][0],
  steps: ids.map((id) => [id, sections[id][0]]),
}))
const chapters = computed(() => modules)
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
    ['overview', 'literature'].includes(route.value) ||
    (introIndex.value >= 0 && introIndex.value < chapters.value.length),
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
    ? [route.value, sections[route.value]?.[0]]
    : datasetPage.value
      ? ['dataset', '数据集']
      : isExperiment.value
        ? ['results', '实验结果']
        : library.value
          ? [route.value, '视频资料']
          : chapter.value.steps[stepIndex.value],
)
const topic = computed(() => page.value[0])
const method = computed(() => sections[topic.value])
const number = computed(
  () =>
    ({ overview: 'I', literature: 'II', dataset: 'III', results: 'VII' })[topic.value] ||
    (about.value
      ? chapterNumbers[introIndex.value]
      : chapterNumbers[Math.max(0, chapterIndex.value)] + '.' + (stepIndex.value + 1)),
)
const heading = computed(
  () =>
    method.value?.[0] ||
    (topic.value === 'literature' ? '文献综述' : null) ||
    (topic.value === 'teaching' ? '示范视频' : '研究片段'),
)
const chapterActive = (i) => introIndex.value === i || chapterIndex.value === i
function readTab() {
  if (introIndex.value >= 0) return 'method'
  if (['overview', 'dataset'].includes(route.value))
    return location.hash.endsWith('/analysis') ? 'analysis' : 'method'
  return 'analysis'
}
const anchor = ref(readTab())
function syncAnchor() {
  anchor.value = readTab()
  nextTick(position)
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
  drawer = ref(false)
const files = ref([]),
  uploading = ref(false)
async function upload(e) {
  const batch = Array.from(e.target.files)
  e.target.value = ''
  files.value = []
  uploading.value = true
  try {
    for (const file of batch) {
      const res = await fetch(url('upload', { name: file.name }), {
        method: 'POST',
        body: file,
        headers: { 'X-Weld-Key': studio.overview.key, 'Content-Type': 'application/octet-stream' },
      })
      const data = await res.json()
      if (!res.ok) throw Error(data.error || '上传失败')
      files.value.push(data.id)
    }
    await load()
    if (files.value.length) studio.clip = files.value[0]
  } catch (ex) {
    err.value = ex.message
  } finally {
    uploading.value = false
  }
}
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
let timer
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
        <a href="#literature" :aria-current="topic === 'literature' ? 'page' : null">文献综述</a>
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
          <a
            class="experiment-entry"
            href="#literature"
            :aria-current="topic === 'literature' ? 'page' : null"
            ><b>II</b>文献综述</a
          >
          <a class="experiment-entry" href="#dataset" :aria-current="datasetPage ? 'page' : null"
            ><b>III</b>多模态数据集</a
          >
          <div v-for="(ch, i) in chapters" :key="ch.title" class="tocgroup">
            <div class="area-name" v-if="i !== 1">{{ i === 0 ? '离线知识提炼' : '在线连续生成' }}</div>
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
            ><b>VII</b>实验结果</a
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
          <nav v-if="['overview', 'dataset'].includes(topic)" class="local-links" aria-label="章节视图">
            <a :href="'#' + topic" :aria-current="anchor === 'method' ? 'location' : null">研究设计</a>
            <a
              :href="'#' + topic + '/analysis'"
              :aria-current="anchor === 'analysis' ? 'location' : null"
              >数据结果</a
            >
          </nav>
          <span v-else-if="introIndex >= 0" class="stage-name"
            >{{ introIndex === 2 ? '在线生成' : '离线知识提炼' }}　·　方法论</span
          >
          <a
            v-else-if="chapterIndex >= 0 && !library"
            class="stage-name"
            :href="'#' + introductions[chapterIndex]"
            >{{
              topic === 'training' ? '离线参数学习' : chapterIndex === 2 ? '在线生成' : '离线知识提炼'
            }}　·　模块 {{ chapterNumbers[chapterIndex] }} 实证结果</a
          >
        </div>
        <Literature v-if="topic === 'literature'" />
        <StudyMethods
          v-else-if="method && anchor !== 'analysis'"
          :part="anchor"
          :id="topic"
          :number="number"
          :steps="moduleSteps"
        />
        <section v-else id="analysis" class="analysis">
          <p v-if="method?.[7]" class="protocol"><b>评估设置</b>{{ method[7] }}</p>
          <div v-if="library" class="step-head result-head">
            <template v-if="!isTeaching"
              ><button
                class="textbtn"
                :disabled="uploading || !!studio.busy"
                @click="$refs.addFiles.click()"
              >
                导入视频</button
              ><input
                ref="addFiles"
                type="file"
                hidden
                multiple
                accept="video/*"
                @change="upload"
              /><span v-if="files.length"
                >已导入 {{ files.length }} 个文件，当前研究批次不变</span
              ></template
            >
            <nav v-if="library" class="views" aria-label="数据来源">
              <a href="#recognition/analysis" :aria-current="!library ? 'page' : null">识别结果</a>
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
                >示范原片</a
              >
            </nav>
          </div>
          <Video v-if="library && studio.overview.clips.length" :key="route" :tracking="false" />
          <AgentStudy v-else-if="!library" :topic="topic" :key="topic" />
        </section>
      </template>
      <p v-else-if="!err" role="status">读取研究数据…</p>
    </main>
  </div>
</template>

<style>
.stage-name,
.area-name {
  font-size: 14px;
  font-weight: 600;
  color: #005e93;
  white-space: nowrap;
}
.area-name {
  margin: 6px 10px 3px;
  letter-spacing: 1.5px;
  color: #486378;
}
@media (max-width: 760px) {
  .stage-name {
    white-space: normal;
  }
}
</style>
