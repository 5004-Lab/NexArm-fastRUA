<script setup>
import { computed } from 'vue'
import katex from 'katex'
import 'katex/dist/katex.min.css'
import Pane from './Pane.vue'
import Methodology from './Methodology.vue'
import SignalDiagram from './SignalDiagram.vue'
import { sections } from './methodBank.js'
const contributions = [
  [
    'perception',
    '如何在强噪声与跨模态异步下准确识别操作行为？',
    '像素追踪易受强视觉噪声与遮挡漂移影响，且异步讲解无法直接给出微幅动作的起止边界与类别。',
    '构建时空显著捕获与光流动力学联合识别链路，从非结构化示范中解耦连续轨迹 Pᵢ 与规范行为类别 yᵢ。',
  ],
  [
    'discovery',
    '如何用形式化操作经验本体解释模块一的识别结果？',
    '仅凭动作标签缺乏情境与物理因果解释，传统共现图谱实体粗放、存在大量“未知”节点且未定义运动基元。',
    '建立含 5 类操作情境、5 类物理约束与 4 类物理标定运动基元的经验知识图谱本体，将识别结果解释为可复用技能拓扑。',
  ],
  [
    'generation',
    '如何将离线操作经验注入实时在线连续轨迹生成？',
    '离散语义先验难以直接驱动高频平滑运动，且纯自回归或普通基线缺乏跨示范经验约束。',
    '提出经验引导的快慢协同连续策略：离线将本体图谱注入深层注意力，在线以速度锚定与三次 B 样条残差解码平滑连续轨迹。',
  ],
]
const fields = [
  [
    '原片与选段',
    'video · sha256 · split',
    '每窗记录原片、起止秒数和固定用途。按原片分区，操作类别取自模型推断。',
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
          <b>摘要</b
          >　具身连续示范学习面临非结构化感知困难、操作经验隐性化以及离线推理延迟三大瓶颈。针对上述挑战，本文构建了一套<b>操作经验驱动的具身智能体系统</b>：首先，面向强噪声条件下的操作解析需求，提出显式操作行为视觉线索提取框架，从多模态示范中定量提取连续轨迹、动力学特征并辨识规范行为类别；其次，为弥合观测行为与物理机理间的鸿沟，构建情境感知操作经验知识图谱（EMO-KG），沿姿态力场、界面几何、过程相位三维分解情境，结合物理标定运动基元结构化沉淀隐性经验；最后，在线阶段采取经验引导的快慢协同连续策略解码架构，在冻结离线图谱的基础上联合速度趋势锚定及三次 B 样条残差输出高频平滑轨迹。多模型消融实验、跨范式定量对比验证了所提方法的优越性。
        </p>
        <div class="pair-boundary">
          <div>
            <b>离线阶段 · 线索提取及本体构建 (IV–V)</b><span>Offline Extraction & Context-Aware Ontology</span>多模态示范 →
            视觉动力学解析 (IV) → 操作经验图谱 Gₜᵣ (V)
          </div>
          <div>
            <b>在线阶段 · 经验协同连续解码 (VI)</b><span>Online Experience-Guided Fast-Slow Decoding</span>Gₜᵣ +
            实时视觉观测 → 残差样条策略解码 → 连续轨迹 Ŷ
          </div>
        </div>
        <h3>科学问题及研究创新</h3>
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
              <tr v-for="[module, question, gap, innovation] in contributions" :key="module">
                <th>
                  {{ question }}
                </th>
                <td class="wrapcell">{{ gap }}</td>
                <td>
                  <a :href="'#' + module">{{ sections[module][0] }}</a>
                </td>
                <td class="wrapcell">{{ innovation }}</td>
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
      <template v-if="id === 'overview'">
        <h3>任务适配边界</h3>
        <p class="notation">
          跨任务复用的是基元表征、图结构及条件解码接口。更换任务时需指定交互点、动作词表与坐标系，重新估计技能图并验证策略。当前实证以二维图像轨迹为监督，三维末端执行器轨迹需要独立的空间标定与运动参考。
        </p>
      </template>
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
              ['前段编码', '', 'X, I, Gₜᵣ'],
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
