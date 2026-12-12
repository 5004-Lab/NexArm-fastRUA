<script setup>
import { computed } from 'vue'
import { fmt } from './research.js'
const props = defineProps({ clock: Object, duration: Number, count: Number, phase: String })
const time = computed(() => (props.duration * props.clock.frame.value) / Math.max(1, props.count - 1))
</script>
<template>
  <div class="controls scrub">
    <button class="primary" @click="clock.play" :disabled="count < 2">
      {{ clock.playing.value ? '暂停' : clock.frame.value === count - 1 ? '重播' : '播放' }}
    </button>
    <input
      type="range"
      aria-label="轨迹时间"
      :value="clock.frame.value"
      min="0"
      :max="count - 1"
      @input="clock.seek(+$event.target.value)"
    />
    <span>{{ fmt(time) }} / {{ fmt(duration) }} s</span>
    <select aria-label="回放速度" v-model.number="clock.speed.value">
      <option v-for="v in [0.25, 0.5, 1, 2, 4]" :value="v">{{ v }}×</option>
    </select>
    <b v-if="phase" class="source">{{ phase }}</b>
  </div>
</template>
<style scoped>
.scrub {
  margin: 13px 0 5px;
}
.scrub span {
  font-size: 16px;
  white-space: nowrap;
}
@media (max-width: 600px) {
  .scrub input {
    order: -1;
    flex-basis: 100%;
  }
  .scrub .primary {
    padding: 6px 11px;
  }
  .scrub {
    gap: 8px;
  }
}
</style>
