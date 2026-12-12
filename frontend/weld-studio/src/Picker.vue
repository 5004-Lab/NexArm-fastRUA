<script setup>
import { computed } from 'vue'
import { sample, studio, select, splitName, loadModel } from './research.js'
defineProps({ model: Boolean })
const choices = computed(() =>
  studio.overview.samples.map((x, i) => ({
    id: x.id,
    label: [
      String(i + 1).padStart(3, '0'),
      studio.overview.geometry[x.geometry],
      x.seam_mm + ' mm',
      splitName[x.split],
    ].join(' · '),
  })),
)
</script>
<template>
  <div class="controls">
    <label v-if="model"
      >模型<select :value="studio.model" @change="loadModel($event.target.value)">
        <option v-for="id in studio.overview.models" :key="id">{{ id }}</option>
      </select></label
    >
    <label
      >轨迹样本<select :value="studio.selected" @change="select($event.target.value)">
        <option v-for="x in choices" :key="x.id" :value="x.id">{{ x.label }}</option>
      </select></label
    >
    <label v-if="studio.history.generated.length"
      >生成记录<select v-model="studio.generated">
        <option value="">原始模型输出</option>
        <option v-for="id in studio.history.generated" :key="id" :value="id">{{ id }}</option>
      </select></label
    >
    <span class="source">{{
      studio.generated
        ? '自定义推理'
        : sample.kind === 'simulation'
          ? '模型输出 · 合成工况'
          : '模型输出 · 采集工况'
    }}</span>
  </div>
</template>
