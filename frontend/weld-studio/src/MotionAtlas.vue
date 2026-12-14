<script setup>
import { computed } from 'vue'
import { phase, population, occupation, transition, spatial, degrees, states } from './topology.js'
import { fmt } from './research.js'
import { series } from './paper.js'
import Pane from './Pane.vue'
import Plate from './Plate.vue'
import MatrixPlot from './MatrixPlot.vue'
const props = defineProps({ g: Object, r: Object, topic: String })
const rows = computed(() => props.g.rows.filter((x) => x.split === props.r.split))
const profiles = computed(() => phase(props.r))
const family = computed(() => [...new Set(props.g.rows.map((x) => x.decision.label))])
const phasePortrait = computed(() =>
  family.value.map((name, i) => {
    const list = props.g.rows.filter((x) => x.decision.label === name)
    return {
      title: name + ' · n = ' + list.length,
      xlabel: '水平位移 / D',
      ylabel: '竖直位移 / D',
      equal: true,
      lines: list.map((x) => {
        const size = Math.hypot(x.width, x.height)
        return series(
          x.code,
          x.xy.map(([a, b]) => [
            ((a - x.xy[0][0]) * x.width) / size,
            ((x.xy[0][1] - b) * x.height) / size,
          ]),
          x.code === props.r.code ? 1 : i,
          { dash: '', width: x.code === props.r.code ? 3 : 1.3 },
        )
      }),
    }
  }),
)
const hist = computed(() => [...new Set(props.g.rows.map((d) => d.decision.label))])
const cross = computed(() => {
  const data = props.g.rows,
    x = hist.value,
    y = [...new Set(data.map((d) => d.plan.first))]
  return {
    x,
    y,
    values: y.map((a) =>
      x.map((b) => data.filter((d) => d.plan.first === a && d.decision.label === b).length),
    ),
  }
})
const clock = computed(() => props.r.motion)
</script>
<template>
  <template v-if="topic === 'trajectory'">
    <Pane title="运动节律" :name="r.code + '-phase'" graphic>
      <Plate :panels="profiles.slice(0, 3)" :legend="false" />
      <template #caption
        >对应点位移按画幅对角线 D 归一化。曲率取相邻方向转角除以局部平均段长，短段可放大噪声。</template
      ></Pane
    > </template
  ><template v-if="topic === 'patterns'"
    ><Pane title="四状态的后验占用" :name="r.code + '-post'" graphic>
      <Plate :panels="profiles.slice(3)" :columns="2" :legend="false" />
      <template #caption>各时刻的四项后验和为 1。状态按模型索引编号。</template></Pane
    >
  </template>
  <template v-if="['detect'].includes(topic)">
    <div class="pair">
      <Pane title="图像平面驻留分布" :name="r.code + '-dwell'" graphic>
        <MatrixPlot :chart="spatial(r)" label="网格驻留 / s" />
        <template #caption
          >按本窗轨迹包围盒分格，x 向右，y 向下。总时长 {{ fmt(clock.duration, 3) }} s。</template
        ></Pane
      >
      <Pane title="基元分布" :name="r.code + '-exposure'">
        <table class="research-table">
          <thead>
            <tr>
              <th>状态</th>
              <th>驻留 / s</th>
              <th>行程 / D</th>
              <th>速率 / D·s⁻¹</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(k, i) in states">
              <th>{{ k }}</th>
              <td>{{ fmt(clock.dwell[i], 4) }}</td>
              <td>{{ fmt(clock.travel[i], 4) }}</td>
              <td>{{ fmt(clock.travel[i] / clock.dwell[i], 4) }}</td>
            </tr>
          </tbody>
        </table>
        <p class="notation">
          {{ r.code }}　行程 {{ fmt(clock.path, 4) }} D<br />交互边界推断　{{
            r.concept.boundary || '未知'
          }}
        </p></Pane
      >
    </div>
  </template>
  <template v-if="['techniques', 'recognition', 'dataset'].includes(topic)">
    <Pane title="按操作类别分组的轨迹族" name="motion-shapes" graphic>
      <Plate :panels="phasePortrait" :legend="false" />
      <template #caption
        >每条轨迹始于原点，纵轴向上。各子图的横纵比例一致，坐标范围随类别变化。</template
      ></Pane
    >
    <details>
      <summary>操作模式分布矩阵</summary>
      <div class="pair">
        <Pane title="操作模式标签变化" name="semantic-shift" graphic>
          <MatrixPlot :chart="cross" label="行 · 视觉初判　列 · 跨模态判别 / 窗" integer />
          <template #caption>记录两次语义判断的联合频数，未使用人工真值。</template></Pane
        >
        <Pane title="各操作类别的基元组成" name="technique-signatures" graphic>
          <MatrixPlot :chart="occupation(g.rows)" label="各类别的基元时间占比" />
          <template #caption>行末为片段数。按模型推断的类别分组，显示组内平均状态占用。</template></Pane
        >
      </div>
    </details></template
  >
  <details v-if="topic === 'techniques'">
    <summary>跨片段分布</summary>
    <Pane title="跨示范特征空间" name="latent-space" graphic>
      <Plate :panels="population(g.rows)" />
      <template #caption
        >每点对应一段示范，颜色表示模型推断的类别。净位移为首末点距离，D 为画幅对角线。</template
      ></Pane
    >
  </details>
  <template v-if="['net', 'patterns'].includes(topic)">
    <div v-if="topic === 'patterns'" class="pair">
      <Pane title="单窗状态转移" :name="r.code + '-state'" graphic
        ><MatrixPlot :chart="transition([r])" label="起始状态（行）到后继状态（列）" /><template
          #caption
          >{{ r.code }} · 转移后验按行归一化。</template
        ></Pane
      >
      <Pane title="同分区的跨示范转移" :name="r.split + '-state'" graphic
        ><MatrixPlot :chart="transition(rows)" label="起始状态（行）到后继状态（列）" /><template
          #caption
          >{{ rows.length }} 个窗内的期望转移频数汇总后按行归一化。</template
        ></Pane
      >
    </div>
    <Pane v-if="topic === 'net'" title="图谱结构分布" :name="r.split + '-degrees'" graphic>
      <Plate :panels="degrees(g, r.split)" :legend="false" :columns="2" /><template #caption
        >左图按当前分区统计不同邻居数，右图为训练窗的对数似然。</template
      ></Pane
    >
  </template>
</template>
