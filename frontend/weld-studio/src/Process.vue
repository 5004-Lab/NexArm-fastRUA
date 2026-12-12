<script setup>
defineProps({ goal: String, problem: String, input: String, output: String })
</script>
<template>
  <dl class="module-io" aria-label="研究模块">
    <div
      v-for="[k, v] of [
        ['目标', goal],
        ['难点', problem],
        ['输入', input],
        ['输出', output],
      ]"
      :key="k"
    >
      <dt>{{ k }}</dt>
      <dd>{{ v }}</dd>
    </div>
  </dl>
</template>
<style scoped>
.module-io {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 6px 24px;
  margin: 12px 0 23px;
  line-height: 1.55;
  color: var(--ink);
}
.module-io div {
  display: grid;
  grid-template-columns: 3em 1fr;
}
.module-io dt {
  color: var(--blue);
  font-weight: 600;
}
.module-io dd {
  margin: 0;
}
@media (max-width: 1220px) {
  .module-io {
    grid-template-columns: 1fr;
  }
}
</style>
