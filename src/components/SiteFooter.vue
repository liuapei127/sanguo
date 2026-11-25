<script setup>
defineEmits(['navigate'])
</script>

<template>
  <footer class="site-footer">
    <div class="footer-inner">
      <div class="footer-brand">
        <span class="footer-seal">典</span>
        <div>
          <strong>名著智库</strong>
          <p>让每一次提问，都能回到原著本身。</p>
        </div>
      </div>
      <div class="footer-links">
        <button @click="$emit('navigate', 'home')">首页</button>
        <button @click="$emit('navigate', 'chat')">智能问答</button>
        <button @click="$emit('navigate', 'rag')">RAG 流程</button>
        <button @click="$emit('navigate', 'library')">知识库</button>
        <button @click="$emit('navigate', 'figures')">人物图谱</button>
      </div>
      <div class="footer-note">
        <span>Milvus + 阿里云百炼真实 RAG 驱动</span>
        <span>语料来源：《三国演义》《红楼梦》《水浒传》《西游记》</span>
      </div>
    </div>
  </footer>
</template>
