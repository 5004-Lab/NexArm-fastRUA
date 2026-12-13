<script setup>
import { computed, ref, watch, shallowRef } from 'vue'
import { studio, request, fmt, downloadJson, videoNo } from './research.js'
import Transcript from './Transcript.vue'
const props = defineProps({ clip: Object, time: Number, evidence: Object })
const emit = defineEmits(['replay'])
const queue = computed(() => studio.jobs.scenes || {})
const results = shallowRef(null)
const mode = ref('document')
const rows = ref()
const issue = ref('')
const selected = computed(() => props.clip.id)
const source = computed(() => (results.value?.id === selected.value ? results.value : null))
const automatic = computed(() => !!source.value?.windows?.length)
const visual = computed(() => (automatic.value ? source.value : props.evidence))
const words = computed(() => source.value?.transcript || [])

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
    const dy =
      row.getBoundingClientRect().top -
      box.getBoundingClientRect().top -
      (box.querySelector('thead')?.offsetHeight || 0)
    if (dy < 0 || row.getBoundingClientRect().bottom > box.getBoundingClientRect().bottom)
      box.scrollTop += dy
  },
  { flush: 'post' },
)
</script>
<template>
  <section aria-label="视频文本" class="scene dock">
    <div class="dock-title">
      <b>视频文本</b>
      <nav aria-label="结果类型" class="views">
        <button
          v-for="[k, label] in [
            ['document', '文稿'],
            ['visual', '画面'],
            ['audio', '语音'],
            ['subtitles', '字幕'],
          ]"
          :key="k"
          :aria-pressed="mode === k"
          @click="mode = k"
        >
          {{ label }}
        </button>
      </nav>
      <button class="textbtn" v-if="source" @click="downloadJson(videoNo(selected) + '-scene', source)">
        导出 JSON
      </button>
    </div>
    <p role="alert" v-if="issue" class="error">{{ issue }}</p>
    <Transcript v-if="mode === 'document'" :source="source" :number="videoNo(selected)" />
    <div v-else-if="entries.length" class="rows" ref="rows">
      <table>
        <thead>
          <tr>
            <th>时间区间 / s</th>
            <th v-if="mode === 'visual'">状态</th>
            <th>{{ mode === 'visual' ? '操作内容' : '文本' }}</th>
          </tr>
        </thead>
        <tbody>
          <tr
            v-for="(w, i) in entries"
            :key="mode + i"
            :class="{ active: i === active }"
            @click="$emit('replay', w)"
          >
            <td>
              <button class="textbtn">{{ fmt(w.start) }} – {{ fmt(w.end) }}</button>
            </td>
            <td v-if="mode === 'visual'">{{ w.activity || '—' }}</td>
            <td class="wrapcell">
              {{ mode === 'visual' && w.action && w.action !== '不确定' ? w.action : w.text || '—' }}
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <p v-else-if="!issue" class="empty">
      暂无{{ mode === 'visual' ? '画面' : mode === 'audio' ? '语音' : '字幕' }}结果
    </p>
  </section>
</template>
<style scoped>
.scene {
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
}
.scene .dock-title {
  flex-shrink: 0;
}
.scene .dock-title {
  justify-content: flex-start;
  gap: 10px;
}
.scene .views {
  margin-right: auto;
  gap: 0;
}
.scene .views button {
  padding: 4px 10px;
}
.rows {
  flex: 1;
  min-height: 0;
  overflow: auto;
}
td,
th {
  font-size: 15px;
  padding: 7px 12px;
}
td:not(.wrapcell) {
  width: 1%;
}
td button {
  font-size: 15px;
}
tr.active td {
  background: #e4f2ff;
}
tbody tr {
  cursor: pointer;
}
.empty {
  margin: 16px;
  color: var(--muted);
}
@media (max-width: 600px) {
  .scene .dock-title {
    gap: 6px;
  }
  .scene .views button {
    padding-inline: 6px;
  }
}
</style>
