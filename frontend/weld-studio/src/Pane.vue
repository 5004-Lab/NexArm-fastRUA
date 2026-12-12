<script setup>
import { ref } from 'vue'
import { saveFigure } from './publication.js'
const props = defineProps({ title: String, name: String, graphic: Boolean })
const element = ref(),
  full = ref(false)
async function enlarge() {
  if (full.value) {
    if (document.fullscreenElement) await document.exitFullscreen()
    full.value = false
  } else {
    try {
      await element.value.requestFullscreen()
    } catch {}
    full.value = true
  }
}
function fullscreen() {
  full.value = !!document.fullscreenElement
}
const busy = ref(false),
  message = ref('')
async function save(ext) {
  busy.value = true
  message.value = ''
  try {
    await saveFigure(element.value, props.name || props.title || 'weld-rua', ext)
  } catch (e) {
    message.value = e.message
  } finally {
    busy.value = false
  }
}
</script>
<template>
  <figure
    ref="element"
    class="figure"
    :class="{ wide: full }"
    @fullscreenchange="fullscreen"
    @keydown.esc="full = false"
  >
    <div class="figurebar">
      <strong>{{ title }}</strong>
      <div class="actions">
        <slot name="tools" />
        <button
          v-if="graphic"
          class="textbtn"
          :aria-label="'导出' + title + ' SVG'"
          @click="save('svg')"
        >
          SVG ↓
        </button>
        <button
          v-if="graphic"
          class="textbtn"
          :aria-label="'导出' + title + ' PNG'"
          title="7.25 英寸 · 600 dpi"
          :disabled="busy"
          @click="save('png')"
        >
          PNG ↓
        </button>
        <button class="textbtn" :aria-label="(full ? '退出放大' : '放大') + title" @click="enlarge">
          {{ full ? '退出放大' : '放大 ↗' }}
        </button>
      </div>
    </div>
    <p v-if="message" role="alert" class="error">{{ message }}</p>
    <div class="visual"><slot /></div>
    <figcaption v-if="$slots.caption"><slot name="caption" /></figcaption>
  </figure>
</template>
