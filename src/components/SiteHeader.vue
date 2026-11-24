<script setup>
import { ref } from 'vue'

defineProps({ current: { type: String, default: 'home' } })
const emit = defineEmits(['navigate'])

const menuOpen = ref(false)
const navs = [
  { id: 'home', label: '首页' },
  { id: 'chat', label: '智能问答' },
  { id: 'rag', label: 'RAG 流程' },
  { id: 'library', label: '知识库' },
  { id: 'figures', label: '人物图谱' }
]

function navigate(id) {
  menuOpen.value = false
  emit('navigate', id)
}
</script>

<template>
  <header class="site-header">
    <div class="header-inner">
      <button class="brand" @click="navigate('home')">
        <span class="brand-seal">典</span>
        <span class="brand-copy">
          <strong>名著智库</strong>
          <small>《三国演义》·《红楼梦》智能问答</small>
        </span>
      </button>

      <nav class="nav">
        <button
          v-for="n in navs"
          :key="n.id"
          :class="['nav-item', { active: current === n.id }]"
          @click="navigate(n.id)"
        >
          {{ n.label }}
        </button>
      </nav>

      <button class="header-cta" @click="navigate('chat')">
        开始提问
        <svg viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6" /></svg>
      </button>

      <button
        class="menu-toggle"
        :aria-expanded="menuOpen"
        aria-label="切换导航菜单"
        @click="menuOpen = !menuOpen"
      >
        <svg viewBox="0 0 24 24">
          <path v-if="!menuOpen" d="M4 7h16M4 12h16M4 17h16" />
          <path v-else d="M6 6l12 12M18 6L6 18" />
        </svg>
      </button>
    </div>

    <nav v-if="menuOpen" class="mobile-nav">
      <button
        v-for="n in navs"
        :key="n.id"
        :class="['mobile-nav-item', { active: current === n.id }]"
        @click="navigate(n.id)"
      >
        {{ n.label }}
      </button>
    </nav>
  </header>
</template>
