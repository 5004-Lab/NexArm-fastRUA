<script setup>
import { computed, ref, watch, shallowRef } from 'vue'
import { studio, request, fmt, downloadJson } from './research.js'
const props = defineProps({ clip: Object, time: Number, evidence: Object, teaching: Boolean })
const emit = defineEmits(['replay', 'results'])
const queue = computed(() => studio.jobs.scenes || {})
const results = shallowRef(null)
const mode = ref('visual')
const rows = ref()
const issue = ref('')
const selected = computed(() => props.clip.id)
const source = computed(() => (results.value?.id === selected.value ? results.value : null))
const automatic = computed(() => !!source.value?.windows.length)
const visual = computed(() => (automatic.value ? source.value : props.evidence))
const words = computed(() => source.value?.transcript || [])
const channel = computed(() => (mode.value === 'visual' ? 'video' : mode.value))
const entries = computed(() =>
  mode.value === 'audio'
    ? words.value
    : mode.value === 'subtitles'
      ? source.value?.captions || []
      : visual.value?.windows || [],
)
const active = computed(() =>
  entries.value.findIndex((w) => w.start <= props.time && w.end > props.time),
)
const status = {
  reading: '正在读取视频',
  transcribing: '正在识别讲解',
  recognizing: '正在识别字幕',
  loading: '正在加载视觉模型',
  analyzing: '正在解析画面',
  waiting: '等待显存',
  retry: '等待重试',
  offline: '服务离线',
}
function progress(role) {
  const q = queue.value[role]
  if (!q) return ''
  if (q.status === 'offline') return status.offline
  if (q.done.includes(selected.value)) return '完成'
  if (q.failed.includes(selected.value) && q.current !== selected.value) return '等待重试'
  if (q.current === selected.value)
    return q.status === 'analyzing'
      ? '已解析至 ' + fmt(q.second, 1) + ' s'
      : status[q.status] || '解析中'
  return '等待解析'
}
const revision = computed(() =>
  ['audio', 'video', 'subtitles']
    .map((role) => {
      const service = queue.value[role]
      return service?.done.includes(selected.value)
        ? 'done'
        : service?.current === selected.value
          ? service.second
          : ''
    })
    .join('/'),
)
watch(
  [selected, revision],
  async ([id], _, clean) => {
    const controller = new AbortController()
    clean(() => controller.abort())
    try {
      const r = await request('scene', { id }, null, controller.signal)
      if (!controller.signal.aborted) {
        results.value = r
        emit('results', r)
        issue.value = ''
      }
    } catch (e) {
      if (!controller.signal.aborted) issue.value = e.message
    }
  },
  { immediate: true },
)
watch(
  selected,
  (id, _, clean) => {
    mode.value = 'visual'
    const timer = setTimeout(() => {
      if (!source.value?.complete || !source.value?.transcribed || !source.value?.ocr_complete)
        request('focus', {}, { id }).catch((e) => {
          if (id === selected.value) issue.value = e.message
        })
    }, 500)
    clean(() => clearTimeout(timer))
  },
  { immediate: true },
)
watch(
  active,
  () => {
    const box = rows.value,
      row = box?.querySelector('.active')
    if (!box || !row) return
    const dy = row.getBoundingClientRect().top - box.getBoundingClientRect().top
    if (dy < 0 || dy + row.offsetHeight > box.clientHeight) box.scrollTop += dy
  },
  { flush: 'post' },
)
</script>
<template>
  <section class="scene" aria-label="自动视频解析">
    <div class="switch">
      <nav class="views" aria-label="解析内容">
        <button :aria-pressed="mode === 'visual'" @click="mode = 'visual'">画面理解</button>
        <button :aria-pressed="mode === 'audio'" @click="mode = 'audio'">原声</button>
        <button :aria-pressed="mode === 'subtitles'" @click="mode = 'subtitles'">字幕</button>
        <button v-if="teaching" :aria-pressed="mode === 'list'" @click="mode = 'list'">视频目录</button>
      </nav>
      <button
        class="textbtn"
        v-if="source && (automatic || words.length || source.captions.length)"
        @click="downloadJson(selected + '-scene', source)"
      >
        导出 JSON
      </button>
    </div>
    <slot v-if="mode === 'list'" />
    <template v-else>
      <div class="model">
        <span>{{
          mode === 'visual' ? visual?.model || queue.video?.model : queue[channel]?.model
        }}</span>
        <span>{{
          mode === 'visual' && !automatic && visual?.model
            ? '已有解读'
            : mode === 'visual' && source?.missing_windows
              ? source.missing_windows + ' 段证据不足'
              : progress(channel)
        }}</span>
      </div>
      <p role="alert" v-if="issue">{{ issue }}</p>
      <div v-if="entries.length" ref="rows" class="rows">
        <button
          v-for="(w, i) in entries"
          :key="mode + '-' + i"
          class="entry"
          :class="{ active: i === active }"
          @click="$emit('replay', w)"
        >
          <span class="stamp"
            >{{ fmt(w.start, 2) }} – {{ fmt(w.end, 2) }} s
            <span v-if="mode === 'visual'">{{ [w.scene, w.activity].filter(Boolean).join(' · ') }}</span>
          </span>
          <b v-if="w.action && w.action !== '不确定'">{{ w.action }}</b>
          <span>{{ w.text || w.error }}</span>
          <span v-if="mode === 'visual' && w.instruction_text" class="speech"
            >{{ w.instruction_source === 'ocr' ? '字幕' : '原声' }}　{{ w.instruction_text }}</span
          >
          <span v-for="m in w.measurements" :key="m.run" class="subtitle"
            >Δu {{ fmt(m.du_px, 1) }} px　Δv {{ fmt(m.dv_px, 1) }} px　{{ m.count }} 点</span
          >
        </button>
      </div>
      <p v-else-if="mode === 'audio' && source?.transcribed">
        {{ source.transcript === null ? '此视频没有音轨' : '未识别到清晰语音' }}
      </p>
      <p v-else-if="mode === 'subtitles' && source?.ocr_complete">未检测到清晰的中文字幕</p>
      <div v-else-if="mode === 'visual' && words.length" class="rows">
        <h3>同步讲解</h3>
        <button
          class="entry"
          v-for="u in words"
          :key="u.start"
          @click="$emit('replay', u)"
          :class="{ active: u.start <= time && u.end > time }"
        >
          <span class="stamp">{{ fmt(u.start) }} – {{ fmt(u.end) }} s</span>{{ u.text }}
        </button>
      </div>
      <div v-else-if="mode === 'visual' && teaching"><slot /></div>
      <p v-else-if="mode === 'visual' && evidence?.interpret_error">{{ evidence.interpret_error }}</p>
      <p v-else-if="!queue[channel]">解析服务未连接</p>
    </template>
  </section>
</template>
<style scoped>
.scene {
  min-width: 0;
}
.switch,
.model,
.stamp {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
}
.switch {
  min-height: 44px;
}
.switch .views {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
}
.views button {
  border: none;
  background: #f4f7fa;
  border-radius: 0;
  padding: 6px 10px;
  color: var(--ink);
}
.views button[aria-pressed='true'] {
  color: #00639f;
  background: #e2f1fb;
  font-weight: 600;
}
.model {
  color: #435e74;
  margin: 8px 0;
  font-size: 15px;
}
.model span:last-child {
  color: #007562;
}
.rows {
  max-height: clamp(280px, 25vw, 480px);
  overflow: auto;
  scrollbar-width: thin;
}
.rows .entry {
  display: grid;
  gap: 5px;
  white-space: normal;
  overflow-wrap: anywhere;
  line-height: 1.6;
  padding: 12px 14px;
  width: 100%;
  text-align: left;
  border: 0;
  border-radius: 0;
  background: #f6f8fa;
  margin-bottom: 6px;
  height: auto;
}
.rows .active,
.rows .entry:hover {
  background: #e7f3fb;
}
.stamp {
  color: #0064a1;
  font-variant-numeric: tabular-nums;
}
.speech {
  color: #125a50;
}
.subtitle {
  color: #475f71;
}
</style>
