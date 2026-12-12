<script setup>
import {
  computed,
  ref,
  onMounted,
  onBeforeUnmount,
  defineAsyncComponent,
  watch,
  nextTick,
  onErrorCaptured,
} from 'vue'
import { studio, load, jobLabels, recent, poll } from './research.js'
import Graph from './Graph.vue'
const Video = defineAsyncComponent(() => import('./Video.vue'))
const Collection = defineAsyncComponent(() => import('./Collection.vue'))
const Learning = defineAsyncComponent(() => import('./Learning.vue'))
const Training = defineAsyncComponent(() => import('./Training.vue'))
const Transfer = defineAsyncComponent(() => import('./Transfer.vue'))
const Experiments = defineAsyncComponent(() => import('./Experiments.vue'))
const Legacy = defineAsyncComponent(() => import('./Legacy.vue'))

const pages = [
  [
    '经验提炼',
    [
      ['experience', '视频经验提炼', Video],
      ['pairs', '配对经验图谱', Graph],
      ['collection', '示范采集', Collection],
    ],
  ],
  [
    '经验学习',
    [
      ['learning', '局部连续参考轨迹', Learning],
      ['training', '联合微调', Training],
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
      ['experiments', '留出示范评估', Experiments],
      ['comparison', '策略对照', Experiments],
      ['results', '视频轨迹实验', Legacy],
    ],
  ],
  [
    '研究资料',
    [
      ['data', '原始视频', Legacy],
      ['knowledge', '轨迹标注', Legacy],
      ['protocol', '训练语料', Legacy],
    ],
  ],
]
const chapters = computed(() =>
  pages
    .map(([title, list]) => [title, list.filter((x) => x[2] !== Legacy || studio.overview?.legacy)])
    .filter((x) => x[1].length),
)
const hash = ref(location.hash.slice(1))
const page = computed(
  () => chapters.value.flatMap((x) => x[1]).find((x) => x[0] === hash.value) || pages[0][1][0],
)
const drawer = ref(false),
  err = ref(''),
  ready = ref(false)
const topic = computed(() => chapters.value.find((x) => x[1].includes(page.value))?.[0])
const go = () => {
  drawer.value = false
  err.value = ''
  hash.value = location.hash.slice(1)
  window.scrollTo({ top: 0, behavior: 'instant' })
}
const linkToJob = computed(
  () =>
    ({ train: 'training', ppo: 'residual', generate: 'learning', extract: 'experience' })[
      studio.busy?.job
    ],
)
watch(page, (v) => (document.title = v[1] + ' · Weld-RUA'), { immediate: true })
let tick
async function bootstrap() {
  err.value = ''
  try {
    await load()
    ready.value = true
    await poll()
    clearInterval(tick)
    tick = setInterval(() => {
      if (!document.hidden || studio.busy) poll()
    }, 1800)
  } catch (e) {
    err.value = e.message
  }
}
onMounted(() => {
  window.addEventListener('hashchange', go)
  bootstrap()
})
onBeforeUnmount(() => {
  window.removeEventListener('hashchange', go)
  clearInterval(tick)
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
        <a href="#experience">观看示范</a><a href="#learning">生成轨迹</a><a href="#transfer">三维仿真</a
        ><a href="#experiments">实验</a>
      </nav>
      <button class="hamburger textbtn" :aria-expanded="drawer" @click="drawer = !drawer">
        目录 {{ drawer ? '×' : '☰' }}
      </button>
    </div>
  </header>
  <div class="wrap paper">
    <aside :class="{ open: drawer }">
      <div class="toc">
        <div class="contents">研究目录</div>
        <nav aria-label="研究目录">
          <div v-for="[title, links] in chapters" :key="title" class="tocgroup">
            <strong :class="{ here: title === topic }">{{ title }}</strong>
            <a
              v-for="[id, label] in links"
              :key="id"
              :href="'#' + id"
              @click="drawer = false"
              :aria-current="page[0] === id ? 'page' : null"
              >{{ label }}</a
            >
          </div>
        </nav>
      </div>
    </aside>
    <main>
      <p v-if="err" role="alert" class="notice error">
        {{ err }} <button @click="bootstrap">重新载入</button>
      </p>
      <p v-if="!ready && !err" role="status">正在读取研究数据…</p>
      <template v-if="ready">
        <div v-if="studio.modelError" role="alert" class="notice error">
          服务器状态暂不可用 · {{ studio.modelError }}
        </div>
        <div v-if="studio.busy" class="notice" role="status">
          <a :href="'#' + linkToJob">{{ jobLabels[studio.busy.job] }}进行中</a>
          <span v-if="studio.busy.total">{{ studio.busy.step }} / {{ studio.busy.total }}</span>
        </div>
        <div v-if="recent?.status === 'error'" role="alert" class="notice error">
          {{ recent.error }} · {{ recent.id }}
          <button class="textbtn" @click="recent = null">关闭</button>
        </div>
        <component
          v-if="page[2] !== Legacy"
          :is="page[2]"
          :key="page[0]"
          :page="page[0]"
          :title="page[1]"
        />
        <Legacy
          v-if="studio.overview.legacy"
          v-show="page[2] === Legacy"
          :page="page[2] === Legacy ? page[0] : null"
          :title="page[1]"
        />
        <footer>
          <span>Weld-RUA　焊接操作经验研究</span>
          <a href="https://roboterax.github.io/Fast-RUA/#abstract" target="_blank" rel="noreferrer"
            >Fast-RUA 项目 ↗</a
          >
        </footer>
      </template>
    </main>
  </div>
</template>
