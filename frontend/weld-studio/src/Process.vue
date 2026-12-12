<script setup>
defineProps({ steps: Array, lead: String, problem: String })
function reveal(name) {
  document.getElementById(name)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
}
</script>
<template>
  <p class="research-brief"><b>目标</b> {{ lead }}<br /><b>难点</b> {{ problem }}</p>
  <div class="progress-nav" role="navigation" aria-label="研究步骤">
    <button v-for="([key, title], i) in steps" :key="key" @click="reveal(key)">
      <b>0{{ i + 1 }}</b
      >{{ title }}
    </button>
  </div>
</template>
<style scoped>
.research-brief {
  max-width: 52em;
  font-size: 18px;
  color: #385571;
  line-height: 1.85;
}
.research-brief b {
  margin-right: 9px;
  font-size: 17px;
  color: #193f5e;
}
.progress-nav {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  margin: 23px 0 28px;
  border-block: 1px solid var(--line);
  padding: 12px 0;
  gap: 12px;
}
.progress-nav button {
  position: relative;
  flex: 1;
  min-width: max-content;
  text-align: left;
  border: 0;
  background: none;
  padding: 4px 0;
  font-size: 17px;
  font-weight: 500;
}
.progress-nav button b {
  font: italic 20px Georgia;
  color: #0067a5;
  margin-right: 11px;
}
.progress-nav button:not(:last-child)::after {
  content: '⟶';
  position: absolute;
  right: 10%;
  color: #7f9aaf;
}
@media (max-width: 1100px) {
  .progress-nav button:not(:last-child)::after {
    display: none;
  }
}
@media (max-width: 660px) {
  .progress-nav button {
    flex-basis: 45%;
    font-size: 16px;
  }
  .research-brief {
    font-size: 17px;
  }
}
</style>
