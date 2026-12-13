<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import { steps } from './methods.js'

const props = defineProps({ id: String, number: String })
const step = computed(() => steps[props.id])
const math = (expression) =>
  katex.renderToString(expression, { displayMode: true, strict: 'ignore', trust: false })
</script>
<template>
  <div class="explain" role="group" :aria-label="step[0]">
    <div class="equations">
      <div v-for="i in [1, 2]" :key="i" class="eq">
        <div class="equation">
          <div class="math" v-html="math(step[i * 2 - 1])"></div>
          <span>({{ number }}.{{ i }})</span>
        </div>
        <p class="notation">{{ step[i * 2] }}</p>
      </div>
    </div>
  </div>
</template>
<style scoped>
.equations {
  display: contents;
}
.eq {
  min-width: 0;
  align-self: start;
}
.explain {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 20px;
  align-items: center;
  margin: 12px 0;
}
.explain .equation {
  font-size: 15px;
  gap: 7px;
  padding: 8px 10px;
  margin-top: 0;
}
.explain .figure {
  margin: 0;
  min-width: 0;
}
.explain .notation {
  font-size: 15px;
  line-height: 1.6;
}
.eq:last-child p {
  margin-bottom: 0;
}
.rule-notes summary {
  cursor: pointer;
  color: #005c95;
  font-weight: 600;
}
.rule-notes th {
  white-space: nowrap;
}
.rule-notes {
  overflow: auto;
}
@media (max-width: 1190px) {
  .explain {
    grid-template-columns: 100%;
    gap: 8px;
  }
  .explain .figure {
    width: 100%;
    max-width: 670px;
    justify-self: center;
  }
}
</style>
