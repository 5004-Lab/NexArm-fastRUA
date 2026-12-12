<script setup>
import { computed } from 'vue'
import { sample, studio, select, label, condition, splitName, loadModel } from './research.js'
defineProps({ model: Boolean, pair: Boolean })
const rows = computed(() => studio.overview.samples.filter((x) => x.side === 'B'))
const choices = computed(() =>
  rows.value.map((x) => ({
    value: x.id.slice(0, -1) + sample.value.side,
    label: label(x).split(' · ').slice(0, -1).join(' · ') + '　' + splitName[x.split],
  })),
)
function switchSide(side) {
  select(sample.value.id.slice(0, -1) + side)
}
</script>
<template>
  <div class="controls">
    <label v-if="model && studio.overview.models.length > 1"
      >模型<select :value="studio.model" @change="loadModel($event.target.value)">
        <option v-for="id in studio.overview.models" :key="id">{{ id }}</option>
      </select></label
    >
    <label
      >示范对<select :value="studio.selected" @change="select($event.target.value)">
        <option v-for="x in choices" :key="x.value" :value="x.value">{{ x.label }}</option>
      </select></label
    >
    <div class="seg" aria-label="示范条件">
      <button
        v-for="side in ['A', 'B']"
        :key="side"
        :aria-pressed="!studio.generated && sample.side === side"
        @click="switchSide(side)"
      >
        {{ side }}
        {{
          condition[
            studio.overview.samples.find((x) => x.pair === sample.pair && x.side === side)?.condition
          ]
        }}
      </button>
    </div>
    <label v-if="!pair && studio.history.generated.length"
      >生成记录<select v-model="studio.generated">
        <option value="">随示范对切换</option>
        <option v-for="id in studio.history.generated" :key="id" :value="id">{{ id }}</option>
      </select></label
    >
    <span class="source" v-if="!studio.generated || pair">{{
      sample.kind === 'simulation' ? '仿真示范' : '采集示范'
    }}</span>
  </div>
</template>
