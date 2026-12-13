<script setup>
defineProps({ count: Number })
const studies = [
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
]
</script>

<template>
  <section aria-label="实证样本">
    <p class="protocol">
      <b>实证对象</b>　{{ count }} 段焊接操作示范。原始语句、类别和图谱实体保留样本中的领域用语。
    </p>
    <details>
      <summary>应用研究参照</summary>
      <p v-for="[key, title, venue, href, result, gap] in studies" :key="key" class="notation">
        <a :href="href" target="_blank" rel="noopener noreferrer">{{ title }}</a
        >（{{ venue }}）　{{ result }}{{ gap }}
      </p>
    </details>
  </section>
</template>
