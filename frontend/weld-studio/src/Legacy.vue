<script setup>
import { onMounted, watch, onBeforeUnmount, nextTick, ref } from 'vue'
import * as plots from './archivePlots.js'
import { studio } from './research.js'
const props = defineProps(['page', 'title'])
let archive, sheet
const error = ref('')
const replay = ref(null)
const source = ref('')
function replayClip(c, available) {
  error.value = ''
  const [start, end] = c.range
  if (available) {
    source.value =
      '/fastrua/rl/research/video?id=' + encodeURIComponent(c.video) + '#t=' + start + ',' + end
    replay.value.showModal()
    return
  }
  const clip = studio.overview.clips.find(
    (v) => v.source_id === c.source && v.start <= start && v.end >= end,
  )
  if (!clip) {
    error.value = '本地数据包未包含该实验时段的完整视频。'
    return
  }
  studio.clip = clip.id
  studio.seek = { id: clip.id, time: start - clip.start }
  location.hash = 'experience'
}
async function open() {
  if (!props.page) {
    archive?.pauseLegacy()
    return
  }
  try {
    const key = props.page
    archive ??= await import(/* @vite-ignore */ '/fastrua/rl/project.js')
    archive.setPlots(plots)
    if (!sheet) {
      const resp = await fetch('/fastrua/rl/project.css')
      sheet = document.createElement('style')
      sheet.textContent = '@scope (.appendix) {' + (await resp.text()) + '}'
      document.head.append(sheet)
    }
    await nextTick()
    if (key === props.page) await archive.legacyPage(key, replayClip)
  } catch (e) {
    error.value = e.message
  }
}
onMounted(open)
watch(() => props.page, open)
onBeforeUnmount(() => {
  archive?.pauseLegacy()
  plots.closePlots()
  sheet?.remove()
})
</script>
<template>
  <div class="appendix">
    <h1>{{ title }}</h1>
    <p v-if="error" class="error">{{ error }}</p>
    <p id="status" role="status"></p>
    <section id="methods" hidden></section>
    <section id="data" hidden></section>
    <section id="knowledge" hidden></section>
    <section id="protocol" hidden></section>
    <section id="results" hidden></section>
    <dialog ref="replay" aria-label="实验片段回放" @close="source = ''">
      <div class="title">
        <h2>实验片段回放</h2>
        <button @click="replay.close()">关闭</button>
      </div>
      <video
        v-if="source"
        :src="source"
        controls
        autoplay
        muted
        playsinline
        style="width: min(86vw, 960px); max-height: 72vh"
      ></video>
    </dialog>
    <dialog id="enlarge">
      <div class="title">
        <h2>论文图</h2>
        <button>关闭</button>
      </div>
      <div id="enlarged"></div>
    </dialog>
  </div>
</template>
<style>
.appendix {
  --teal: #086b69;
  --gray: #415d74;
  padding-top: 0;
}
.appendix h1 {
  font-size: clamp(32px, 3vw, 45px);
  margin-bottom: 22px;
}
.appendix :is(.grid, .equal) {
  grid-template-columns: minmax(0, 1fr);
}
.appendix
  :is(.caption, .legend, small, button, input, select, td, th, textarea, .btn, .stats span, .light) {
  font-size: 16px;
}
.appendix #enlarge {
  width: min(1440px, 96vw);
  border: 0;
  max-height: 98vh;
}
.appendix #enlarged img {
  width: 100%;
  max-height: 84vh;
  object-fit: contain;
  cursor: default !important;
}
.appendix #enlarge::backdrop {
  background: #112a3ac4;
}
.appendix .fig {
  width: 100%;
}
.appendix .archive-figure {
  padding: 0 12px;
}
.appendix .scene.paper-stage,
.appendix .scene.paper-stage #space {
  position: static;
  height: auto;
  overflow: visible;
  background: #fff;
  padding: 0 8px;
}
.appendix .paper-stage svg {
  position: static;
}
</style>
