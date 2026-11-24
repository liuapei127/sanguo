<script setup>
defineProps({
  sources: { type: Array, default: () => [] },
  figures: { type: Array, default: () => [] }
})
</script>

<template>
  <aside class="sources">
    <div class="src-head">
      <h3>检索到的原文</h3>
      <span class="src-count">{{ sources.length }}</span>
    </div>

    <div v-if="!sources.length" class="src-empty">
      <p>提出问题后，这里会展示命中的原著段落。</p>
    </div>

    <div v-else class="src-list">
      <article v-for="(s, i) in sources" :key="s.id" class="src-card">
        <div class="src-card-top">
          <span class="src-index">[{{ i + 1 }}]</span>
          <span class="src-sim">相似度 {{ Math.round(s.similarity * 100) }}%</span>
        </div>
        <p class="src-quote">{{ s.quote }}</p>
        <div class="src-source">— {{ s.source }}</div>
        <div class="tags">
          <span v-for="f in s.figures" :key="f" class="tag">{{ f }}</span>
        </div>
      </article>
    </div>

    <div v-if="figures.length" class="figures">
      <div class="fig-title">相关人物</div>
      <div class="fig-list">
        <span v-for="f in figures" :key="f">{{ f }}</span>
      </div>
    </div>
  </aside>
</template>
