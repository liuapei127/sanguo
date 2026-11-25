<script setup>
defineProps({
  conversations: { type: Array, default: () => [] },
  activeId: { type: String, default: '' },
  kbInfo: {
    type: Object,
    default: () => ({ docsCount: 1, chunks: 0, totalSize: '—' })
  }
})
defineEmits(['new', 'select', 'delete'])
</script>

<template>
  <aside class="sidebar">
    <button class="new-chat" @click="$emit('new')">
      <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14" /></svg>
      新建对话
    </button>

    <div class="side-section">
      <div class="side-label">历史对话</div>
      <ul class="conv-list">
        <li
          v-for="c in conversations"
          :key="c.id"
          :class="['conv-item', { active: c.id === activeId }]"
          @click="$emit('select', c.id)"
        >
          <svg viewBox="0 0 24 24"><path d="M21 11.5a8.4 8.4 0 0 1-9 8.5 9 9 0 0 1-4-.9L3 21l1.9-4.5A8.5 8.5 0 1 1 21 11.5z" /></svg>
          <span class="conv-title">{{ c.title }}</span>
          <span class="conv-time">{{ c.time }}</span>
          <button
            type="button"
            class="conv-del"
            title="删除对话"
            aria-label="删除对话"
            @click.stop="$emit('delete', c.id)"
          >
            ×
          </button>
        </li>
      </ul>
    </div>

    <div class="side-section">
      <div class="side-label">知识库</div>
      <div class="kb-card">
        <div class="kb-icon">卷</div>
        <div class="kb-info">
          <strong>{{ kbInfo.docNames?.length ? kbInfo.docNames.join(' · ') : '三国演义 · 红楼梦 · 水浒传 · 西游记' }}</strong>
          <span>{{ kbInfo.totalSize }} · {{ kbInfo.chunks ? kbInfo.chunks.toLocaleString() + ' 切片' : '已索引' }}</span>
        </div>
        <span class="kb-check">✓</span>
      </div>
      <p class="kb-hint">已挂载 {{ kbInfo.docsCount }} 份文档至 Milvus 向量库，可在知识库页继续上传。</p>
    </div>

    <div class="side-footer">Milvus + 百炼 RAG 实时运行中</div>
  </aside>
</template>
