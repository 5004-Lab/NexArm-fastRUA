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
const links = [
  ['experience', '视频输入'],
  ['timeline', '时序解读'],
  ['detect', '工作点跟踪'],
  ['decompose', '动作基元'],
  ['patterns', '跨视频模式'],
  ['net', '操作经验图谱'],
]
const Graph = defineAsyncComponent(() => import('./Graph.vue'))
const Pilot = defineAsyncComponent(() => import('./Pilot.vue'))
const Learning = defineAsyncComponent(() => import('./Learning.vue'))
const Training = defineAsyncComponent(() => import('./Training.vue'))
const Transfer = defineAsyncComponent(() => import('./Transfer.vue'))
const Experiments = defineAsyncComponent(() => import('./Experiments.vue'))
const Legacy = defineAsyncComponent(() => import('./Legacy.vue'))

const modules = [
  ['经验提炼', links],
  [
    '经验学习',
    [
      ['learning', '连续参考轨迹', Learning],
      ['pilot', '小样本训练', Pilot],
      ['training', '联合微调', Training],
      ['pairs', '仿真配对示范', Graph],
    ],
  ],
  [
    '经验迁移',
    [
      ['transfer', '三维执行轨迹', Transfer],
      ['residual', '残差策略训练', Training],
    ],
  ],
  [
    '实验',
    [
      ['pilotResults', '小样本仿真评估', Pilot],
      ['experiments', '留出示范评估', Experiments],
      ['comparison', '策略对照', Experiments],
      ['results', '视频轨迹实验', Legacy],
    ],
  ],
]
const chapters = computed(() =>
  modules
    .slice(0, studio.overview?.research ? 4 : 1)
    .map(([title, items]) => [
      title,
      items.filter(([id]) => id !== 'results' || studio.overview?.legacy),
    ]),
)
const hash = ref(location.hash.slice(1) || 'experience')
const page = computed(
  () => chapters.value.flatMap(([, items]) => items).find(([id]) => hash.value === id) || links[0],
)
const topic = computed(() => chapters.value.find(([, items]) => items.includes(page.value))?.[0])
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
let observer
function position() {
  observer?.disconnect()
  if (page.value[2] || page.value[0] === 'experience') {
    window.scrollTo({ top: 0, behavior: 'instant' })
    return
  }
  const scroll = () => {
    const el = document.getElementById(page.value[0])
    if (!el) return false
    el.scrollIntoView({ block: 'start', behavior: 'instant' })
    return true
  }
  if (!scroll()) {
    observer = new MutationObserver(() => {
      if (scroll()) observer.disconnect()
    })
    observer.observe(document.querySelector('main'), { childList: true, subtree: true })
  }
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
    await nextTick()
    position()
  } catch (e) {
    err.value = e.message
  }
}
function seek(id, time) {
  studio.clip = id
  studio.seek = { id, time }
}
onMounted(() => {
  window.addEventListener('hashchange', go)
  boot()
})
onBeforeUnmount(() => {
  clearInterval(timer)
  observer?.disconnect()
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
      <a class="wordmark" href="#experience">Weld-RUA</a>
      <nav aria-label="快速访问">
        <a
          v-for="([title, items], index) in chapters"
          :key="title"
          :href="'#' + items[0][0]"
          :aria-current="topic === title ? 'location' : null"
          ><span v-if="index < 3">0{{ index + 1 }}　</span>{{ title }}</a
        >
        <a v-if="studio.overview?.research" href="#pilot">训练追踪</a>
      </nav>
      <button class="hamburger textbtn" @click="drawer = !drawer">目录</button>
    </div>
  </header>
  <div class="wrap paper">
    <aside :class="{ open: drawer }">
      <div class="toc">
        <div class="contents">研究目录</div>
        <nav aria-label="研究目录">
          <div v-for="[title, items] in chapters" :key="title" class="tocgroup">
            <strong :class="{ here: topic === title }">{{ title }}</strong>
            <a
              v-for="[id, label] in items"
              :href="'#' + id"
              :key="id"
              @click="drawer = false"
              :aria-current="page[0] === id ? 'page' : null"
              >{{ label }}</a
            >
          </div>
        </nav>
      </div>
    </aside>
    <main :id="page[2] ? null : 'experience'">
      <p v-if="err || studio.modelError || recent?.error" class="error" role="alert">
        {{ err || studio.modelError || recent?.error }}
        <button v-if="recent?.error" class="textbtn" @click="recent = null">关闭</button>
      </p>
      <div v-if="job && (page[2] ? page[0] !== linkToJob : !isVideoJob)" class="notice" role="status">
        <a :href="'#' + linkToJob">{{ jobLabels[job.job] }}进行中 →</a>
      </div>
      <template v-if="!page[2]">
        <h1>操作经验发现智能体</h1>
        <Process
          goal="从连续动作中发现可重复的操作模式"
          problem="遮挡、反光和镜头移动会干扰动作判断"
          input="焊接视频、片段描述、专家讲解"
          output="动作基元、时序特征、操作经验知识图谱"
        />
        <div v-if="counts" class="stats">
          <div
            v-for="[k, label] in [
              ['candidates', '输入片段'],
              ['decoded', '片段解读'],
              ['accepted', '有效轨迹视频'],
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
          <div class="controls jobs">
            <button class="primary" :disabled="locked" @click="$refs.videos.click()">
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
            <button :disabled="locked || !studio.overview.clips.length" @click="run">更新经验库</button>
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
              导出记录 ↓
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
          <span v-if="report?.stale && !locked" class="source">输入有更新，当前显示上次分析结果。</span>
          <Video v-if="studio.overview.clips.length" />
          <Patterns v-if="report" :report="report" :key="report.id" @seek="seek" />
        </template>
        <p v-else-if="!err" role="status">读取视频索引…</p>
      </template>
      <component
        v-else-if="studio.history"
        :is="page[2]"
        :key="page[0]"
        :page="page[0]"
        :title="page[1]"
      />
      <p v-else-if="!err" role="status">读取模型和训练记录…</p>
      <footer><span>Weld-RUA　焊接操作经验研究</span><a href="#experience">回到视频 ↑</a></footer>
    </main>
  </div>
</template>
<style scoped>
main {
  scroll-margin-top: 62px;
  padding-top: 27px;
}
.headrow nav a[aria-current],
.here {
  color: var(--teal, #007572);
  font-weight: 700;
}
.headrow nav a[aria-current] {
  box-shadow: 0 2px #007572;
}
.headrow nav span {
  font: 14px Arial;
}
aside {
  padding-top: 32px;
}
.toc {
  top: 76px;
  max-height: calc(100dvh - 90px);
}
.tocgroup {
  margin-bottom: 10px;
}
.tocgroup a,
.tocgroup strong {
  padding-top: 3px;
  padding-bottom: 3px;
}
.stats {
  display: flex;
  gap: 6px 22px;
  flex-wrap: wrap;
  margin: 16px 0;
  font-size: 16px;
  color: #486075;
}
.stats b {
  margin-left: 9px;
  color: #007572;
  font-variant-numeric: tabular-nums;
}
@media (max-width: 950px) {
  .headrow nav span {
    display: none;
  }
  .toc {
    max-height: none;
  }
}
.jobs {
  margin: 10px 0;
}
.jobs input[hidden] {
  display: none;
}
.jobs select {
  font-size: 15px;
}
</style>
