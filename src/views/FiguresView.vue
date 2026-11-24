<script setup>
import { ref, computed, onMounted } from 'vue'

defineEmits(['go'])
const kingdoms = ref(['全部', '蜀汉', '曹魏', '东吴', '其他'])
const figures = ref([])
const totalIdentified = ref(0)
const activeKingdom = ref('全部')
const loading = ref(true)
const errorMsg = ref('')

const filtered = computed(() =>
  activeKingdom.value === '全部'
    ? figures.value
    : figures.value.filter((f) => f.kingdom === activeKingdom.value)
)

async function loadFigures() {
  loading.value = true
  errorMsg.value = ''
  try {
    const resp = await fetch('/api/figures')
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`)
    const data = await resp.json()
    if (Array.isArray(data.kingdoms) && data.kingdoms.length) {
      kingdoms.value = data.kingdoms
    }
    figures.value = Array.isArray(data.figures) ? data.figures : []
    totalIdentified.value = Number(data.total_identified || figures.value.length)
  } catch (err) {
    errorMsg.value = `无法加载真实人物统计：${err.message}`
  } finally {
    loading.value = false
  }
}

onMounted(loadFigures)
</script>

<template>
  <div class="page">
    <div class="page-wrap">
      <div class="page-head">
        <div>
          <div class="eyebrow">CHARACTERS</div>
          <h1>人物图谱</h1>
          <p>
            基于已索引的《三国演义》全书切片实时统计（全书共识别 {{ totalIdentified || '—' }} 位人物，此处收录出场频次最高的前 {{ figures.length || 32 }} 位核心人物）。
          </p>
        </div>
        <button class="btn-primary" @click="$emit('go', 'chat')">带着人物去提问</button>
      </div>

      <!-- 筛选 -->
      <div class="filter-bar">
        <button
          v-for="k in kingdoms"
          :key="k"
          :class="['filter-chip', { active: activeKingdom === k }]"
          @click="activeKingdom = k"
        >
          {{ k }}
        </button>
        <span class="filter-count">
          当前展示 {{ filtered.length }} 位（高频图谱 Top {{ figures.length }} / 全书共识别 {{ totalIdentified }} 位）
        </span>
      </div>

      <div v-if="loading" class="empty-tip">正在从已索引语料实时统计人物分布…</div>
      <div v-else-if="errorMsg" class="empty-tip">{{ errorMsg }}</div>

      <!-- 人物卡片 -->
      <div v-else class="figure-grid">
        <article
          v-for="f in filtered"
          :key="f.id"
          class="figure-card figure-card--clickable"
          @click="$emit('go', 'chat', { figure: f.name })"
        >
          <div :class="['figure-seal', 'king-' + f.kingdom]">{{ f.mark }}</div>
          <div class="figure-title">
            <h3>{{ f.name }}</h3>
            <span v-if="f.zi && f.zi !== '—'">字{{ f.zi }}</span>
          </div>
          <div class="figure-meta">
            <span :class="['kingdom-tag', 'king-' + f.kingdom]">{{ f.kingdom }}</span>
            <span class="figure-role">{{ f.role }}</span>
          </div>
          <p class="figure-desc">{{ f.desc }}</p>
          <div class="figure-tags">
            <span v-for="t in f.tags" :key="t">{{ t }}</span>
          </div>
          <div class="figure-chapter">
            <span>首见 · {{ f.chapter }}</span>
            <span class="figure-ask">去提问 →</span>
          </div>
        </article>
      </div>

      <div class="tip-bar">
        <span class="tip-mark">说明</span>
        以上出场次数、涉及回目、共现关系与摘录均直接统计自 Milvus 已索引的真实《三国演义》语料。点击任意人物即可优先围绕该人物进入真实 RAG 问答。
      </div>
    </div>
  </div>
</template>
