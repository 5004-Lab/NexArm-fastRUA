<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import Pane from './Pane.vue'
import Methodology from './Methodology.vue'
import { steps as details } from './methods.js'
import SignalDiagram from './SignalDiagram.vue'
import { sections } from './methodBank.js'
const contributions = [
  [
    '#perception',
    '微幅动作如何判别？',
    '单帧难以分开锯齿、月牙与三角。弧光和烟尘遮住转向点，讲解可能跨越多个示范。',
    '多模态时空解耦',
    '让视觉模型选择复看范围，把点轨迹和有时标的语句送回同一判断过程。',
  ],
  [
    '#discovery',
    '隐性意图怎样表达？',
    '动作词共现难以说明采用动作的原因。',
    '异构技能拓扑归纳',
    '将工况语义与基元行程、驻留和转移概率绑定到同一示范。',
  ],
  [
    '#generation',
    '经验如何影响续写？',
    '离散手法名缺少转向时刻和幅度信息，二维摆动和推进还会相互耦合。',
    '在线图条件注意力',
    '向语言路径末端注入运动拓扑投影，由时间查询从当前观测解码后续动作。',
  ],
]
const fields = [
  [
    '原片与选段',
    'video · sha256 · split',
    '每窗记录原片、起止秒数和固定用途。七部教学原片，沿用既有候选窗，无人工手法真值。',
  ],
  [
    '视频与文稿',
    'times · document',
    '按显示时间索引 64 帧。语音转写、画面字幕各自保留起止时刻。重叠语句全部送入反思。',
  ],
  ['视觉观测', 'xy ∈ ℝ⁶⁴ˣ²', '各轴按画幅归一化。水平、垂直位置和对应速度用于观察，不以速度判别类别。'],
  [
    '运动基元',
    'motion · 63 × 4',
    '相邻点组成 63 个运动区间。按状态保存驻留、行程与 4 × 4 期望转移次数。',
  ],
  ['语义证据', 'plan · decision · quote', '记录工具、初判、反思及引用的原句。无引用时保留空值。'],
  ['经验路径', 'concept · revision', '情境、动作、意图和依据随归纳批次保存。仅训练图进入在线策略。'],
  [
    '学习接口',
    'I₁₆ · X₁:₃₂ · Y₃₃:₆₄',
    '每步一窗。图像、图路径及观测前段构成输入。后段 32 个光流观测点提供均方误差监督。',
  ],
]
const props = defineProps({ id: String, part: String, number: String, steps: Array })
const row = computed(() => sections[props.id])
const eq = computed(() =>
  katex.renderToString(row.value[5], { displayMode: true, throwOnError: true, trust: false }),
)
</script>
<template>
  <section class="methods" :aria-label="part === 'method' ? '方法' : '原理'">
    <template v-if="part === 'method'">
      <template v-if="id === 'overview'">
        <p class="abstract">
          <b>摘要</b>　本文研究 35
          段教学示范中隐性运枪经验对动作续写的贡献。离线阶段从多模态片段提炼运动基元和工艺语义，归纳具有时序转移关系的异构技能图。在线阶段将冻结的图先验和当前观测注入
          Fast-RUA 的因果注意力，一次生成 32
          个连续值位置。实验分别检验运动拓扑、语义信息和独立无图训练的作用。
        </p>
        <div class="pair-boundary">
          <div>
            <b>离线技能凝练　IV · V</b><span>Offline Skill Consolidation</span>示范集 →
            运动后验与工艺语义 → 冻结的训练图 Gₜᵣ
          </div>
          <div>
            <b>在线图条件动作生成　VI</b><span>Online Graph-Conditioned Action Generation</span>Gₜᵣ +
            当前图像与历史观测 → Fast-RUA → 32 步轨迹
          </div>
        </div>
        <h3>科学问题与方法选择</h3>
        <div class="study-scroll">
          <table class="research-table process">
            <thead>
              <tr>
                <th>科学问题</th>
                <th>已有方法的局限</th>
                <th>方法选择</th>
                <th>核心创新点</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="(q, i) in contributions" :key="i">
                <th>
                  <a :href="q[0]">{{ q[1] }}</a>
                </th>
                <td v-for="item in q.slice(2)" class="wrapcell">{{ item }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </template>
      <div class="argument">
        <div><b>研究问题</b>{{ row[1] }}</div>
        <dl>
          <dt>输入</dt>
          <dd>{{ row[2] }}</dd>
          <dt>输出</dt>
          <dd>{{ row[3] }}</dd>
        </dl>
      </div>
      <Pane title="技术路线" :name="'Weld-RUA-' + id + '-architecture'" graphic>
        <SignalDiagram :stages="row[4]" :title="row[0]" />
        <template #caption>{{ row[0] }}</template>
      </Pane>
      <div class="equation">
        <div class="math" v-html="eq"></div>
        <span>({{ number }}.0)</span>
      </div>
      <p class="notation">{{ row[6] }}</p>
      <template v-if="id === 'dataset'">
        <h3>单窗数据结构</h3>
        <div class="study-scroll">
          <table class="research-table process">
            <thead>
              <tr>
                <th>数据层</th>
                <th>字段或维度</th>
                <th>构造及用途</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="[kind, fieldsInRow, scope] in fields" :key="kind">
                <th>{{ kind }}</th>
                <td>{{ fieldsInRow }}</td>
                <td class="wrapcell">{{ scope }}</td>
              </tr>
            </tbody>
          </table>
        </div>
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
    <Methodology v-if="id === 'dataset'" :id="id" :number="number" />
    <section v-for="([key], i) in steps" class="derivation" :key="key">
      <h3>
        <span>{{ number }}.{{ i + 1 }}</span
        >　{{ sections[key][0] }} <a :href="'#' + key">查看结果</a>
      </h3>
      <Methodology :id="key" :number="number + '.' + (i + 1)" />
    </section>
  </section>
</template>

<style scoped>
.abstract {
  line-height: 1.85;
  margin: 10px 0 21px;
}
.article table.process:has(th:nth-child(4)) {
  table-layout: fixed;
  width: 100%;
  margin-bottom: 20px;
}
.article table.process:has(th:nth-child(4)) :is(th, td) {
  white-space: normal;
  line-height: 1.6;
  vertical-align: top;
  min-width: 135px;
}
.article table.process:has(th:nth-child(4)) th:last-child {
  width: 31%;
}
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

<style scoped>
.derivation {
  margin: 25px 0;
}
.derivation h3 {
  font-size: 19px;
  line-height: 1.65;
  margin: 0;
}
.derivation h3 span {
  color: #005e93;
}
.derivation h3 a {
  font-size: 15px;
  float: right;
  font-weight: 500;
}
</style>

<style scoped>
.pair-boundary {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 340px), 1fr));
  gap: 14px;
  line-height: 1.7;
  font-size: 15px;
  margin: 18px 0 26px;
}
.pair-boundary div {
  background: #f2f7fb;
  padding: 13px 16px;
}
.pair-boundary b,
.pair-boundary span {
  display: block;
}
.pair-boundary b {
  font-size: 17px;
  color: #005e97;
}
.pair-boundary span {
  font: italic 16px/1.65 Georgia;
  margin-bottom: 5px;
}
</style>
