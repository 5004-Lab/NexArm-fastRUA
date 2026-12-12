<script setup>
import { studio, method, splitName, quality, select } from './research.js'
import { computed, ref } from 'vue'
const ov = studio.overview
const phase = ref('test')
const rows = computed(() => ov.samples.filter((r) => r.side === 'A' && r.split === phase.value))
function show(id) {
  select(id.slice(0, -1) + 'B')
  location.hash = 'experience'
}
</script>
<template>
  <h1>示范采集</h1>
  <p class="lead">
    同一位焊工在同一工件上进行两次示范。一次使用基准条件，另一次只改变局部条件，比较动作如何调整。
  </p>
  <h2>数据来源</h2>
  <div class="tablebox">
    <table>
      <thead>
        <tr>
          <th>数据</th>
          <th>现有数量</th>
          <th>用途</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>原始视频</td>
          <td>{{ ov.archive.videos }} 部</td>
          <td>回看和筛选</td>
        </tr>
        <tr>
          <td>人工操作片段</td>
          <td>{{ ov.archive.segments }} 段</td>
          <td>视频证据和操作描述</td>
        </tr>
        <tr>
          <td>二维轨迹候选</td>
          <td>{{ ov.archive.whole + ov.archive.partial }} 段</td>
          <td>局部运动分析</td>
        </tr>
        <tr>
          <td>真实配对示范</td>
          <td>{{ ov.archive.paired }} 对</td>
          <td>待实验室采集和复核</td>
        </tr>
        <tr>
          <td>仿真配对示范</td>
          <td>{{ ov.samples.length / 2 }} 对</td>
          <td>关系建模和连续动作学习</td>
        </tr>
      </tbody>
    </table>
  </div>
  <section class="chapter">
    <h2>气体保护焊采集计划</h2>
    <p>
      首批计划 {{ ov.plan.operators }} 位焊工，每人完成 {{ ov.plan.geometries }} 类接头、每类
      {{ ov.plan.repetitions }} 次配对，共
      {{ ov.plan.planned }} 条示范。采集前按焊工分组，避免同源轨迹跨组。
    </p>
    <div class="controls">
      <a class="btn" :href="method('template', { id: 'plan' })">采集清单 CSV ↓</a
      ><a class="btn" :href="method('template', { id: 'track' })">轨迹模板 CSV ↓</a>
    </div>
    <details>
      <summary>如何从单目视频取得三维轨迹</summary>
      <p>
        使用相机内参、已知尺寸的工件参考系和工具标记，逐帧估计工具姿态，再将工具尖端投影到焊缝局部参考系。仅有弧光亮点的旧视频保留二维观测。
      </p>
      <div class="tablebox">
        <table>
          <thead>
            <tr>
              <th>信号</th>
              <th>字段</th>
              <th>单位</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>时间</td>
              <td>time_s</td>
              <td>s</td>
            </tr>
            <tr>
              <td>纵向、横向、法向</td>
              <td>s_mm, lateral_mm, height_mm</td>
              <td>mm</td>
            </tr>
            <tr>
              <td>工作角、前进角</td>
              <td>work_rad, travel_rad</td>
              <td>rad</td>
            </tr>
          </tbody>
        </table>
      </div>
    </details>
  </section>
  <section class="chapter">
    <h2>现有仿真配对</h2>
    <div class="controls">
      <div class="seg">
        <button v-for="s in ['train', 'val', 'test']" :aria-pressed="phase === s" @click="phase = s">
          {{ splitName[s] }} · {{ ov.pairs[s] }} 对
        </button>
      </div>
      <a :href="method('download', { id: 'demos' })">示范数据 ↓</a>
    </div>
    <div class="tablebox">
      <table>
        <thead>
          <tr>
            <th>示范对</th>
            <th>接头</th>
            <th>长度 / mm</th>
            <th>区间</th>
            <th>证据</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="r in rows" :key="r.id">
            <td>{{ r.pair }}</td>
            <td>{{ ov.geometry[r.geometry] }}</td>
            <td>{{ r.seam_mm }}</td>
            <td>{{ r.region.map((x) => Math.round(100 * x) + '%').join(' – ') }}</td>
            <td><button class="textbtn" @click="show(r.id)">查看图谱 →</button></td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>
