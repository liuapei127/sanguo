<script setup>
import { ref, watch, nextTick } from 'vue'

const props = defineProps({
  sources: { type: Array, default: () => [] },
  figures: { type: Array, default: () => [] },
  activeBook: { type: String, default: '全部' },
  activeFigure: { type: String, default: '' },
  highlightedIndex: { type: Number, default: -1 },
  highlightSeq: { type: Number, default: 0 }
})

const cardRefs = ref([])
const expandedIds = ref(new Set())

function toggleExpand(id) {
  const next = new Set(expandedIds.value)
  if (next.has(id)) next.delete(id)
  else next.add(id)
  expandedIds.value = next
}

function displayText(s) {
  const full = s.full_content || s.quote || ''
  if (expandedIds.value.has(s.id)) return full
  return s.quote || full
}

function canExpand(s) {
  const full = s.full_content || ''
  const quote = s.quote || ''
  return full.length > 140 || full.length > quote.length
}

watch(
  () => [props.highlightedIndex, props.highlightSeq],
  async ([idx]) => {
    if (idx < 0 || idx >= props.sources.length) return
    const target = props.sources[idx]
    if (target?.id) {
      const next = new Set(expandedIds.value)
      next.add(target.id)
      expandedIds.value = next
    }
    await nextTick()
    const el = cardRefs.value[idx]
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }
)
</script>

<template>
  <aside class="sources">
    <div class="src-head">
      <h3>检索到的原文</h3>
      <span class="src-count">{{ sources.length }}</span>
    </div>

    <div v-if="(activeBook && activeBook !== '全部') || (activeFigure && activeFigure !== '全部')" class="src-filter-banner">
      <template v-if="activeBook && activeBook !== '全部'">
        限定典籍：<strong>《{{ activeBook }}》</strong>
      </template>
      <template v-if="activeFigure && activeFigure !== '全部'">
        {{ activeBook && activeBook !== '全部' ? ' · ' : '' }}优先人物：<strong>{{ activeFigure }}</strong>
      </template>
    </div>

    <div v-if="!sources.length" class="src-empty">
      <p>提出问题后，这里会展示命中的原著段落；点击回答里的 [1] 等角标可直接定位核对。</p>
    </div>

    <div v-else class="src-list">
      <article
        v-for="(s, i) in sources"
        :key="s.id + '-' + i"
        :ref="(el) => { if (el) cardRefs[i] = el }"
        :class="[
          'src-card',
          {
            highlighted: highlightedIndex === i,
            'src-card--expanded': expandedIds.has(s.id)
          }
        ]"
        @click="toggleExpand(s.id)"
      >
        <div class="src-card-top">
          <div class="src-card-left">
            <span class="src-index">[{{ i + 1 }}]</span>
            <span v-if="s.book" class="src-book">{{ s.book }}</span>
          </div>
          <span class="src-sim">相似度 {{ Math.round(s.similarity * 100) }}%</span>
        </div>
        <p class="src-quote">{{ displayText(s) }}</p>
        <div class="src-card-foot">
          <div class="src-source">— {{ s.source }}</div>
          <span v-if="canExpand(s)" class="src-toggle">
            {{ expandedIds.has(s.id) ? '收起' : '展开全文' }}
          </span>
        </div>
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
