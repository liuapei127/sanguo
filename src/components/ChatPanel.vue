<script setup>
import { ref, computed, watch, nextTick } from 'vue'

const props = defineProps({
  messages: { type: Array, default: () => [] },
  draft: { type: String, default: '' },
  thinking: { type: Boolean, default: false },
  selectedFigure: { type: String, default: '全部' },
  suggestions: { type: Array, default: () => [] }
})
const emit = defineEmits(['update:draft', 'update:selectedFigure', 'send', 'pick'])

const scrollEl = ref(null)
const baseFigures = ['全部', '诸葛亮', '曹操', '关羽']
const figureOptions = computed(() =>
  baseFigures.includes(props.selectedFigure)
    ? baseFigures
    : [...baseFigures, props.selectedFigure]
)

const showWelcome = computed(() => props.messages.length === 0 && !props.thinking)

function scrollToBottom() {
  nextTick(() => {
    if (scrollEl.value) {
      scrollEl.value.scrollTop = scrollEl.value.scrollHeight
    }
  })
}

watch(
  () => [
    props.messages.length,
    props.messages[props.messages.length - 1]?.text?.length || 0,
    props.thinking
  ],
  scrollToBottom
)

function onKeydown(e) {
  if (e.isComposing || e.keyCode === 229) return
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    emit('send', props.draft)
  }
}

// 极简的富文本渲染：把 **加粗** 和 [1] 引用标记转成标签
function render(text) {
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\[(\d+)\]/g, '<span class="cite">[$1]</span>')
}
</script>

<template>
  <main class="chat">
    <div ref="scrollEl" class="chat-scroll">
      <div v-if="showWelcome" class="welcome">
        <div class="welcome-seal">义</div>
        <h2>试试问我关于三国的任何问题</h2>
        <p>我会从《三国演义》原著中检索相关段落，再组织成答案，并附上原文出处。</p>
        <div class="suggest-grid">
          <button
            v-for="(s, i) in suggestions"
            :key="i"
            class="suggest"
            @click="emit('pick', s)"
          >
            <span class="q-mark">问</span>{{ s }}
          </button>
        </div>
      </div>

      <div v-else class="messages">
        <div v-for="(m, i) in messages" :key="i" :class="['msg', m.role]">
          <div class="avatar">{{ m.role === 'user' ? '我' : '三' }}</div>
          <div class="bubble">
            <div class="msg-meta">{{ m.role === 'user' ? '你' : '三国智库' }}</div>
            <div class="msg-body" v-html="render(m.text)"></div>
          </div>
        </div>
        <div v-if="thinking" class="msg assistant">
          <div class="avatar">三</div>
          <div class="bubble typing">
            <span></span><span></span><span></span>
            正在检索原著…
          </div>
        </div>
      </div>
    </div>

    <div class="composer">
      <div class="composer-tools">
        <span class="tool-label">限定人物</span>
        <button
          v-for="fig in figureOptions"
          :key="fig"
          :class="['chip', { active: selectedFigure === fig }]"
          @click="emit('update:selectedFigure', fig)"
        >
          {{ fig }}
        </button>
      </div>
      <div class="composer-row">
        <textarea
          :value="draft"
          rows="2"
          placeholder="例如：诸葛亮为什么要北伐？"
          @input="emit('update:draft', $event.target.value)"
          @keydown="onKeydown"
        ></textarea>
        <button
          class="send"
          :disabled="!draft.trim() || thinking"
          @click="emit('send', draft)"
        >
          发送
          <svg viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6" /></svg>
        </button>
      </div>
      <div class="composer-hint">按 Enter 发送 · Shift + Enter 换行 · 已接入 Milvus 向量检索与百炼 Qwen 实时生成</div>
    </div>
  </main>
</template>
