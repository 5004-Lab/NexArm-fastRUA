<script setup>
const works = [
  [
    '焊接行为观测',
    'Digital Twin for Human-Robot Interactive Welding and Welder Behavior Analysis',
    'IEEE/CAA JAS',
    'https://doi.org/10.1109/JAS.2020.1003518',
    '从焊枪速度序列提取频域特征，刻画操作节律。',
    '教学视频中的画面位移还包含镜头运动。遮挡或烟尘可使同一节律呈现不同形状。',
  ],
  [
    '工艺技能库',
    'Teaching robots to weld by leveraging human expertise',
    'RCIM · 2025',
    'https://doi.org/10.1016/j.rcim.2025.103027',
    '将示范中的行进速度、弧长、角度和工艺量整理为技能库，研究机器人焊接复现。',
    '普通教学视频没有同步的物理传感量。本研究聚焦有出处的动作解释和二维续写，无法评价成形质量。',
  ],
  [
    '点运动估计',
    'RAFT: Recurrent All-Pairs Field Transforms for Optical Flow',
    'ECCV · 2020',
    'https://arxiv.org/abs/2003.12039',
    '用特征相关体和循环更新估计像素匹配。',
    '弧光饱和、反射和工具离开画面都会破坏对应，匹配点本身不携带手法语义。',
  ],
  [
    '多模态取证',
    'Qwen3-VL Technical Report',
    '预印本 · 2025',
    'https://arxiv.org/abs/2511.21631',
    '对图像、文字和时序信息进行联合建模，支持空间定位。',
    '讲解可能先于动作，也可能概括整堂课。模型复述讲解并不保证动作在这一时段发生。',
  ],
  [
    '视频智能体',
    'Thinking Beyond Videos: Unifying Video Reasoning and Deep Research for Open-World Video Agents',
    '预印本 · 2026',
    'https://arxiv.org/abs/2608.23329',
    'VideoRover 将视频裁剪及多模态检索纳入逐步决策。',
    '通用问答目标缺少逐点运动监督。本文只开放媒体复看工具，记录初判及反思所见。',
  ],
  [
    '时序知识图',
    'Zep: A Temporal Knowledge Graph Architecture for Agent Memory',
    '预印本 · 2025',
    'https://arxiv.org/abs/2501.13956',
    '将多来源事实组织为可更新的时序关系。',
    '操作目的往往没有被明确说出。关系需要区分出处、解释和未经观测的结果。',
  ],
  [
    '事件记忆',
    'EgoGraph: Temporal Knowledge Graph for Egocentric Video Understanding',
    '预印本 · 2026',
    'https://arxiv.org/abs/2602.23709',
    '对视频实体和跨时段依赖建立图结构，支持追溯。',
    '同名动作可能来自不同情境，跨分区归并还会泄漏验证材料。本文在各分区独立更新实体词表。',
  ],
  [
    '连续动作',
    'π₀: A Vision-Language-Action Flow Model for General Robot Control',
    '预印本 · 2024',
    'https://arxiv.org/abs/2410.24164',
    '借助动作流模型将视觉语言上下文映射为连续动作块。',
    '相机观测点不具有末端控制量的坐标标定。图像域误差与实际控制误差不能互换。',
  ],
  [
    '几何历史',
    'MotionVLA: Injecting Geometric Motion into Vision-Language-Action Model',
    '预印本 · 2026',
    'https://arxiv.org/abs/2606.08288',
    '视觉表征查询运动历史，用轨迹监督引导动作推理。',
    '静止镜头中的微小运动可能使持有末点成为强基线，需直接报告其误差。',
  ],
  [
    '机器人智能体',
    'Fast-RUA: Post-Training a Real-Time Robot-Use Agent',
    '预印本 · 2026',
    'https://arxiv.org/abs/2612.06021',
    '面向实时工具使用和机器人操作开展后训练。',
    '本文将运枪拓扑注入 4B-SFT 基座的路径标记，在前段观测条件下查询未来位置。未复现原论文整套后训练。',
  ],
]
const paths = [
  ['01　操作行为识别', 0, 5, '#perception'],
  ['02　工艺经验表征', 5, 7, '#discovery'],
  ['03　连续动作生成', 7, 10, '#generation'],
]
</script>
<template>
  <section class="review">
    <p class="scope">
      研究范围为焊接操作行为、时序图记忆和连续动作学习。按技术问题组织代表性文献，预印本单独标注。检索截至
      2026 年 12 月。
    </p>
    <section v-for="[name, a, b, url] in paths" :key="name">
      <h3>
        <a :href="url">{{ name }}</a>
      </h3>
      <table>
        <thead>
          <tr>
            <th>代表研究</th>
            <th>已有进展</th>
            <th>教学视频中的未解问题</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="([key, title, venue, href, result, gap], i) in works.slice(a, b)" :key="key">
            <th>
              <a :href="href" target="_blank" rel="noopener noreferrer">[{{ a + i + 1 }}] {{ title }}</a
              ><span>{{ venue }}</span>
            </th>
            <td>{{ result }}</td>
            <td>{{ gap }}</td>
          </tr>
        </tbody>
      </table>
    </section>
    <p class="scope">
      任务边界　手法类别是弱标签，图谱意图是模型提出的假设，预测目标为画面内的点位观测。三者分别需要独立手法标注、专家证据审阅和标定轨迹才能做外部验证。
    </p>
  </section>
</template>
<style scoped>
.review table {
  table-layout: fixed;
  width: 100%;
  border-collapse: collapse;
}
.review tr > * {
  text-align: left;
  white-space: normal;
  line-height: 1.6;
  vertical-align: top;
  padding: 12px 14px;
  border-bottom: 1px solid var(--line);
  font-size: 15px;
  overflow-wrap: anywhere;
}
.review thead {
  background: #f0f5f9;
}
.review th:first-child {
  width: 31%;
}
.review th span {
  display: block;
  font-weight: 400;
  color: var(--muted);
  margin-top: 5px;
}
.review h3 {
  margin: 26px 0 10px;
}
.scope {
  line-height: 1.7;
  margin: 12px 0 20px;
}
@media (max-width: 760px) {
  .review thead {
    display: none;
  }
  .review tr {
    display: grid;
    margin-bottom: 12px;
  }
  .review tr > * {
    display: block;
    width: 100% !important;
    padding: 8px;
  }
  .review th {
    background: #f0f5f9;
  }
}
</style>
