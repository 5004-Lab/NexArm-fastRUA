<script setup>
import { computed, ref } from 'vue'
import { download } from './research.js'
const props = defineProps({ source: Object, number: String })
const stamped = ref(true)
const channel = ref('document')
const channels = {
  document: '完整文稿',
  all: '全部文本',
  transcript: '语音全文',
  captions: '字幕全文',
  windows: '画面描述',
}
const stamp = (time) => new Date(Math.round(time * 1000)).toISOString().slice(11, 23)
const items = computed(() => {
  if (channel.value !== 'all') return props.source?.[channel.value] || []
  return [
    ['transcript', '语音'],
    ['captions', '字幕'],
    ['windows', '画面'],
  ]
    .flatMap(([field, source]) => (props.source?.[field] || []).map((item) => ({ ...item, source })))
    .sort((a, b) => a.start - b.start)
})
const text = computed(() =>
  items.value
    .map((p) => {
      const body = (p.text || p.action || '').trim()
      return body
        ? (stamped.value ? '[' + stamp(p.start) + '] ' : '') +
            (channel.value === 'all' ? '【' + p.source + '】' : '') +
            body
        : ''
    })
    .filter(Boolean)
    .join(stamped.value ? '\n' : '\n\n'),
)
const label = computed(() =>
  channel.value === 'document' ? [...new Set(items.value.map((p) => p.source))].join('、') : '',
)
function save() {
  download(
    props.number + '-' + channel.value + (stamped.value ? '-timed' : '') + '.txt',
    new Blob(['\uFEFF', text.value], { type: 'text/plain;charset=utf-8' }),
  )
}
</script>
<template>
  <div class="manuscript">
    <div class="options">
      <select aria-label="文稿来源" v-model="channel">
        <option v-for="(name, key) in channels" :key="key" :value="key">{{ name }}</option>
      </select>
      <span v-if="label">{{ label }}</span>
      <label><input type="checkbox" v-model="stamped" />时间戳</label>
      <button class="textbtn" :disabled="!text" @click="save">导出 TXT</button>
    </div>
    <textarea
      :key="number + channel"
      :aria-label="channels[channel]"
      readonly
      :value="text"
      :placeholder="source ? '暂无文本' : '读取中…'"
    ></textarea>
  </div>
</template>
<style scoped>
.manuscript {
  min-height: 0;
  flex: 1;
  display: flex;
  flex-direction: column;
}
.options {
  display: flex;
  align-items: center;
  gap: 6px 12px;
  padding: 6px 14px;
  flex-wrap: wrap;
  border-bottom: 1px solid var(--line);
  font-size: 14px;
  color: var(--muted);
}
.options label {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 6px;
  cursor: pointer;
}
.options :is(button, select) {
  font-size: 14px;
  padding: 3px 6px;
}
.options input {
  accent-color: var(--blue);
  margin: 0;
}
textarea {
  flex: 1;
  resize: none;
  min-height: 0;
  width: 100%;
  border: 0;
  border-radius: 0;
  background: white;
  color: var(--ink);
  font:
    16px/1.9 'Segoe UI',
    'Microsoft YaHei',
    sans-serif;
  font-variant-numeric: tabular-nums;
  padding: 12px 16px;
  overflow: auto;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
textarea:focus {
  outline: 2px solid var(--blue);
  outline-offset: -2px;
}
</style>
