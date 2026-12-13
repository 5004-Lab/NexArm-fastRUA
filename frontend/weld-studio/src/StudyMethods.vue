<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import Pane from './Pane.vue'
import Methodology from './Methodology.vue'
import { steps as details } from './methods.js'
import SignalDiagram from './SignalDiagram.vue'
import { sections } from './methodBank.js'
const props = defineProps({ id: String, number: String, steps: Array })
const row = computed(() => sections[props.id])
const eq = computed(() =>
  katex.renderToString(row.value[5], { displayMode: true, throwOnError: true, trust: false }),
)
</script>
<template>
  <section class="methods" aria-labelledby="method-title">
    <h2 id="method-title" class="study-heading"><span>01</span> 方法原理 <small>Methodology</small></h2>
    <div class="argument">
      <div><b>研究问题</b>{{ row[1] }}</div>
      <dl>
        <dt>输入</dt>
        <dd>{{ row[2] }}</dd>
        <dt>输出</dt>
        <dd>{{ row[3] }}</dd>
      </dl>
    </div>
    <Pane :title="row[0] + '原理'" :name="'Weld-RUA-' + id + '-architecture'" graphic>
      <SignalDiagram :stages="row[4]" :title="row[0]" />
      <template #caption
        >{{ row[0] }}。{{
          details[id] && !['recognition', 'techniques'].includes(id)
            ? row[6]
            : '箭头标出各阶段的输出变量。'
        }}</template
      >
    </Pane>
    <Methodology v-if="details[id]" :id="id" :number="number" />
    <template v-if="!details[id] || ['recognition', 'techniques'].includes(id)">
      <div class="equation">
        <div class="math" v-html="eq"></div>
        <span>({{ number }}{{ details[id] ? '.3' : '' }})</span>
      </div>
      <p class="notation">{{ row[6] }}</p></template
    >
    <div v-if="steps?.length" class="crossrefs">
      <a v-for="([key], i) in steps" :key="key" :href="'#' + key"
        >{{ number }}.{{ i + 1 }}　{{ sections[key][0] }}</a
      >
    </div>
  </section>
</template>
