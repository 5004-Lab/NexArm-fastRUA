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
  gap: 9px 25px;
  color: #314d63;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  margin: 17px 0 24px;
  padding: 17px 0;
  font-size: 17px;
  line-height: 1.55;
}
.module-io div {
  display: grid;
  grid-template-columns: 3em auto;
}
.module-io dt {
  font-weight: 600;
  color: var(--navy);
}
.module-io dd {
  margin: 0;
}
.module-io div:nth-child(n + 3) dt {
  color: #007572;
}
@media (max-width: 1050px) {
  .module-io {
    grid-template-columns: 1fr;
  }
}
</style>
