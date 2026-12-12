<script setup>
import { ref, computed, onMounted, onBeforeUnmount, onErrorCaptured } from 'vue'
import { studio, fmt, submit, load, poll, url, recent, downloadJson } from './research.js'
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
    const id = location.hash.slice(1)
    if (id && links.some(([k]) => k === id))
      setTimeout(() => document.getElementById(id)?.scrollIntoView(), 500)
    else if (id) history.replaceState(null, '', '#experience')
  } catch (e) {
    err.value = e.message
  }
}
function seek(id, time) {
  studio.clip = id
  studio.seek = { id, time }
}
onMounted(boot)
onBeforeUnmount(() => clearInterval(timer))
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
        <a href="#experience">示范视频</a><a href="#timeline">时序解读</a><a href="#patterns">模式发现</a
        ><a href="#net">经验图谱</a>
      </nav>
      <button class="hamburger textbtn" @click="drawer = !drawer">目录</button>
    </div>
  </header>
  <div class="wrap paper">
    <aside :class="{ open: drawer }">
      <div class="toc">
        <div class="contents">操作经验提炼</div>
        <nav class="tocgroup" aria-label="分析流程">
          <a v-for="([id, title], i) in links" :href="'#' + id" :key="id" @click="drawer = false"
            ><span class="num">0{{ i + 1 }}</span> {{ title }}</a
          >
        </nav>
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
      </div>
    </aside>
    <main id="experience">
      <h1>操作经验发现智能体</h1>
      <Process
        goal="从连续动作中发现可重复的操作模式"
        problem="遮挡、反光和镜头移动会干扰动作判断"
        input="焊接视频、片段描述、专家讲解"
        output="动作基元、时序特征、操作经验知识图谱"
      />
      <p v-if="err || studio.modelError || recent?.error" class="error" role="alert">
        {{ err || studio.modelError || recent?.error }}
      </p>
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
        <div role="status" v-if="uploading || job" class="notice">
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
      <footer><span>Weld-RUA　焊接操作经验研究</span><a href="#experience">回到视频 ↑</a></footer>
    </main>
  </div>
</template>
<style scoped>
main {
  scroll-margin-top: 62px;
  padding-top: 27px;
}
.stats {
  border-top: 1px solid var(--line);
  padding: 16px 0;
  font-size: 16px;
}
.stats div {
  display: flex;
  justify-content: space-between;
  line-height: 2.15;
  color: #486075;
}
.stats b,
.num {
  color: #007572;
  font-variant-numeric: tabular-nums;
}
.num {
  margin-right: 6px;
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
