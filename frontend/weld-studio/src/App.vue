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
const ToolEvidence = defineAsyncComponent(() => import('./ToolEvidence.vue'))
const MotionAudit = defineAsyncComponent(() => import('./MotionAudit.vue'))
const IntentStudy = defineAsyncComponent(() => import('./IntentStudy.vue'))
const ContextStudy = defineAsyncComponent(() => import('./ContextStudy.vue'))
const TeachingStudy = defineAsyncComponent(() => import('./TeachingStudy.vue'))
const RetrievalStudy = defineAsyncComponent(() => import('./RetrievalStudy.vue'))
const AgentStudy = defineAsyncComponent(() => import('./AgentStudy.vue'))
const Literature = defineAsyncComponent(() => import('./Literature.vue'))
import StudyMethods from './StudyMethods.vue'
import { sections, stepNotes, paperTitle } from './methodBank.js'
import './article.css'
const introductions = ['perception', 'discovery', 'generation']
const chapterNumbers = ['4.1', '4.2', '4.3']
const Paper = defineAsyncComponent(() => import('./Manuscript.vue'))
const essays = {
  overview: '引言',
  definition: '操作经验的定义',
  framework: '研究方法',
  discussion: '讨论',
  conclusion: '结论',
}
const endPages = { discussion: '7　讨论', conclusion: '8　结论' }
const anchors = { case: '6.1　案例分析', ablation: '6.2　消融实验', comparison: '6.3　对比实验', direction: '6.4　方向校正实验', retrieval: '6.5　经验检索实验', corpus: '6.6　教学视频独立评估', phase: '6.7　相位对齐实验', stage: '6.8　动作阶段预测实验', context: '6.9　情境驱动的经验选择', intent: '6.10　操作意图引导的空间推进预测', audit: '6.11　操作轨迹的跨方法评估', evidence: '6.12　工具端部定位复核' }

const modules = [
  ['操作辨识', 'recognition', 'trajectory', 'techniques'],
  ['经验表征', 'detect', 'patterns', 'net'],
  ['动作生成', 'encoding', 'training', 'learning'],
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
    [...Object.keys(essays), 'literature'].includes(route.value) ||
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
    ({
      overview: '1',
      literature: '2',
      definition: '3',
      framework: '4',
      dataset: '5',
      results: '6',
      discussion: '7',
      conclusion: '8',
    })[topic.value] ||
    (about.value
      ? chapterNumbers[introIndex.value]
      : chapterNumbers[Math.max(0, chapterIndex.value)] + '.' + (stepIndex.value + 1)),
)
const heading = computed(
  () =>
    essays[topic.value] ||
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
const teachingPage = computed(() => ({
  net: 'graph', training: 'train', learning: 'test',
})[topic.value])
const anchor = ref(readTab())
const showSourceSplit = ref(location.hash === '#results/corpus/data')
const subsection = ref(location.hash.split('/')[1] || 'all')
function syncAnchor() {
  anchor.value = readTab()
  showSourceSplit.value = location.hash === '#results/corpus/data'
  subsection.value = location.hash.split('/')[1] || 'all'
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
watch(
  heading,
  (item) => (document.title = (topic.value === 'overview' ? paperTitle : item) + ' · Weld-RUA'),
  { immediate: true },
)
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
    timer = setInterval(() => {
      if (!document.hidden) poll().catch((e) => (err.value = e.message))
    }, 3500)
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
        <a href="#overview" :aria-current="topic === 'overview' ? 'page' : null">引言</a>
        <a href="#literature" :aria-current="topic === 'literature' ? 'page' : null">文献综述</a>
        <a href="#framework" :aria-current="topic === 'framework' ? 'page' : null">研究方法</a>
        <a
          v-for="(ch, i) in chapters"
          :key="ch.short"
          :href="'#' + introductions[i]"
          :aria-current="chapterActive(i) ? 'page' : null"
          >{{ ch.short }}</a
        >
        <a href="#dataset" :aria-current="datasetPage ? 'page' : null">数据集</a>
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
            ><b>1</b>引言</a
          >
          <a
            class="experiment-entry"
            href="#literature"
            :aria-current="topic === 'literature' ? 'page' : null"
            ><b>2</b>文献综述</a
          >
          <a
            class="experiment-entry"
            href="#definition"
            :aria-current="topic === 'definition' ? 'page' : null"
            ><b>3</b>操作经验的定义</a
          >
          <a
            class="experiment-entry"
            href="#framework"
            :aria-current="topic === 'framework' ? 'page' : null"
            ><b>4</b>研究方法</a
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
          <a class="experiment-entry" href="#dataset" :aria-current="datasetPage ? 'page' : null"
            ><b>5</b>数据集构建</a
          >
          <a class="experiment-entry" href="#results" :aria-current="isExperiment ? 'page' : null"
            ><b>6</b>实验结果</a
          >
          <a
            class="method-step"
            v-for="(name, key) in anchors"
            :href="'#results/' + key"
            :aria-current="isExperiment && subsection === key ? 'step' : null"
            >{{ name }}</a
          >
          <a
            class="experiment-entry"
            v-for="(name, key) in endPages"
            :href="'#' + key"
            :aria-current="topic === key ? 'page' : null"
            >{{ name }}</a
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
        <div v-if="topic !== 'overview'" class="step-head">
          <h1>
            <span v-if="!library">{{ number }}</span
            >{{ heading }}
          </h1>
          <nav v-if="datasetPage" class="local-links" aria-label="章节视图">
            <a :href="'#' + topic" :aria-current="anchor === 'method' ? 'location' : null">全库分布</a>
            <a
              :href="'#' + topic + '/analysis'"
              :aria-current="anchor === 'analysis' ? 'location' : null"
              >样本明细</a
            >
          </nav>
          <a
            v-else-if="chapterIndex >= 0 && !library"
            class="stage-name"
            :href="'#' + introductions[chapterIndex]"
            >模块方法</a
          >
        </div>
        <nav v-if="topic==='trajectory'" class="trial-tabs" aria-label="观测方法">
          <a href="#trajectory/evidence" :aria-current="subsection==='evidence'?'page':null">端部观测复核</a>
          <a href="#trajectory" :aria-current="subsection!=='evidence'?'page':null">首帧光流轨迹</a>
        </nav>
        <p v-if="stepNotes[topic] && subsection!=='evidence'" class="step-purpose">{{ stepNotes[topic] }}</p>
        <nav v-if="teachingPage" class="trial-tabs" aria-label="研究批次">
          <a :href="'#' + topic" :aria-current="subsection === 'all' ? 'page' : null">{{ topic === 'net' ? '教学原片' : '阶段预测' }}</a>
          <a v-if="topic !== 'net'" :href="'#' + topic + '/phase'" :aria-current="subsection==='phase'?'page':null">相位对齐</a>
          <a v-if="topic !== 'net'" :href="'#' + topic + '/original'" :aria-current="subsection==='original'?'page':null">原始检索</a>
          <a :href="'#' + topic + '/pilot'" :aria-current="subsection === 'pilot' ? 'page' : null">先导实验</a>
        </nav>
        <a v-else-if="topic === 'encoding'" class="textbtn" href="#net">教学原片的训练图谱</a>
        <a v-if="topic === 'dataset'" class="textbtn" href="#results/corpus/data">教学原片筛选 · 原片级划分及窗口明细</a>
        <Paper :key="topic" v-if="essays[topic]" :topic="topic" />
        <Literature v-else-if="topic === 'literature'" />
        <StudyMethods
          v-else-if="method && anchor !== 'analysis'"
          :part="anchor"
          :id="topic"
          :number="number"
          :steps="moduleSteps"
        />
        <section v-else id="analysis" class="analysis">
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
          <TeachingStudy v-else-if="teachingPage && subsection !== 'pilot'" :initial="teachingPage" :phase="topic!=='net' && subsection==='phase'" :stage="topic!=='net' && subsection==='all'" :key="topic+subsection" />
          <ToolEvidence v-else-if="(isExperiment || topic==='trajectory') && subsection==='evidence'" :key="topic" :experiment="isExperiment" />
          <MotionAudit v-else-if="isExperiment && subsection==='audit'" />
          <IntentStudy v-else-if="isExperiment && subsection==='intent'" />
          <ContextStudy v-else-if="isExperiment && subsection==='context'" />
          <TeachingStudy v-else-if="isExperiment && subsection==='stage'" stage key="stage" />
          <TeachingStudy v-else-if="isExperiment && subsection==='phase'" phase key="phase" />
          <TeachingStudy v-else-if="isExperiment && subsection === 'corpus'" :key="showSourceSplit" :initial="showSourceSplit ? 'data' : undefined" />
          <RetrievalStudy v-else-if="isExperiment && subsection === 'retrieval'" />
          <AgentStudy v-else-if="!library" :topic="topic" :key="topic" />
        </section>
      </template>
      <p v-else-if="!err" role="status">读取研究数据…</p>
    </main>
  </div>
</template>

<style>
.step-purpose {
  margin: 0 0 16px;
  line-height: 1.8;
  color: #29445a;
  font-size: 16px;
  max-width: 70em;
}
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
