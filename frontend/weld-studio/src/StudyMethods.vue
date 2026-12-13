<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import Pane from './Pane.vue'
import Methodology from './Methodology.vue'
import { steps as details } from './methods.js'
import SignalDiagram from './SignalDiagram.vue'
import { sections } from './methodBank.js'
const props = defineProps({ id: String, part: String, number: String, steps: Array })
const row = computed(() => sections[props.id])
const eq = computed(() =>
  katex.renderToString(row.value[5], { displayMode: true, throwOnError: true, trust: false }),
)
</script>
<template>
  <section class="methods" :aria-label="part === 'method' ? '方法' : '原理'">
    <template v-if="part === 'method'">
      <div class="argument">
        <div><b>研究问题</b>{{ row[1] }}</div>
        <dl>
          <dt>输入</dt>
          <dd>{{ row[2] }}</dd>
          <dt>输出</dt>
          <dd>{{ row[3] }}</dd>
        </dl>
      </div>
      <Pane :title="'技术路线'" :name="'Weld-RUA-' + id + '-architecture'" graphic>
        <SignalDiagram :stages="row[4]" :title="row[0]" />
        <template #caption>{{ row[0] }}</template>
      </Pane>
      <template v-if="id === 'dataset'">
        <Pane title="连续轨迹输入" graphic name="Weld-RUA-video-batch">
          <SignalDiagram
            :stages="[
              ['原片分组', '', '训练窗'],
              ['前后段切分', '', '32 + 32'],
              ['前段编码', '', 'X, I, K'],
              ['轨迹监督', '', 'Ŷ'],
            ]"
            title="轨迹训练数据流"
          />
          <template #caption>Fast-RUA 的样本切分和图条件输入</template>
        </Pane>
      </template>
      <div class="study-scroll">
        <table class="research-table process">
          <thead>
            <tr>
              <th>环节</th>
              <th>计算操作</th>
              <th>输出</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="([name, op, out], i) in row[4]" :key="name">
              <th>{{ i + 1 }}　{{ name }}</th>
              <td class="wrapcell">{{ op }}</td>
              <td>{{ out }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </template>
    <template v-else>
      <h3>{{ details[id]?.[0] || row[1] }}</h3>
      <Methodology v-if="details[id]" :id="id" :number="number" />
      <template v-if="!details[id] || ['recognition', 'techniques', 'dataset'].includes(id)">
        <div class="equation">
          <div class="math" v-html="eq"></div>
          <span>({{ number }}{{ details[id] ? '.3' : '' }})</span>
        </div>
        <p class="notation">{{ row[6] }}</p></template
      >
    </template>
    <div v-if="steps?.length" class="crossrefs">
      <a v-for="([key], i) in steps" :key="key" :href="'#' + key + '/' + part"
        >{{ number }}.{{ i + 1 }}　{{ sections[key][0] }}</a
      >
    </div>
  </section>
</template>

<style scoped>
.article .process :is(td, th) {
  text-align: left;
}
.process th:first-child {
  width: 24%;
  white-space: nowrap;
}
.process th:last-child {
  width: 16%;
}
@media (max-width: 760px) {
  .process {
    width: 100%;
    table-layout: fixed;
  }
  .process th:first-child {
    width: 32%;
  }
  .process th:last-child {
    width: 22%;
  }
  .article .process.research-table :is(th, td) {
    white-space: normal;
    overflow-wrap: anywhere;
    padding: 6px 5px;
    font-size: 14px;
  }
}
</style>
