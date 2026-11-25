<script setup>
import { ref, computed, watch, nextTick, onUnmounted } from 'vue'

const props = defineProps({
  messages: { type: Array, default: () => [] },
  draft: { type: String, default: '' },
  thinking: { type: Boolean, default: false },
  busy: { type: Boolean, default: false },
  selectedBook: { type: String, default: '全部' },
  selectedFigure: { type: String, default: '全部' },
  suggestions: { type: Array, default: () => [] },
  activeSources: { type: Array, default: () => [] }
})
const emit = defineEmits(['update:draft', 'update:selectedBook', 'update:selectedFigure', 'send', 'pick', 'focus-cite'])

const scrollEl = ref(null)
const busyNotice = ref('')
let noticeTimer = null

const bookOptions = ['全部', '三国演义', '红楼梦', '水浒传', '西游记']
const bookFigurePresets = {
  全部: ['全部', '诸葛亮', '林黛玉', '宋江', '孙悟空', '武松'],
  三国演义: ['全部', '诸葛亮', '曹操', '关羽', '刘备'],
  红楼梦: ['全部', '贾宝玉', '林黛玉', '薛宝钗', '王熙凤'],
  水浒传: ['全部', '宋江', '林冲', '武松', '鲁智深'],
  西游记: ['全部', '孙悟空', '唐僧', '猪八戒', '沙僧']
}
const figureOptions = computed(() => {
  const base = bookFigurePresets[props.selectedBook] || bookFigurePresets['全部']
  return base.includes(props.selectedFigure)
    ? base
    : [...base, props.selectedFigure]
})

function selectBook(book) {
  emit('update:selectedBook', book)
  if (props.selectedFigure !== '全部') {
    const targetList = bookFigurePresets[book] || bookFigurePresets['全部']
    if (!targetList.includes(props.selectedFigure)) {
      emit('update:selectedFigure', '全部')
    }
  }
}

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

watch(
  () => props.busy,
  (isBusy) => {
    if (!isBusy) {
      busyNotice.value = ''
      clearTimeout(noticeTimer)
    }
  }
)

onUnmounted(() => clearTimeout(noticeTimer))

function showBusyHint() {
  busyNotice.value = '正在生成当前回答，请稍候完成后再发送'
  clearTimeout(noticeTimer)
  noticeTimer = setTimeout(() => {
    busyNotice.value = ''
  }, 2600)
}

function onKeydown(e) {
  if (e.isComposing || e.keyCode === 229) return
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    if (props.busy) {
      showBusyHint()
      return
    }
    if (!props.draft.trim()) return
    emit('send', props.draft)
  }
}

function escapeAttr(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

function getMsgSources(msg) {
  if (Array.isArray(msg?.sources) && msg.sources.length) return msg.sources
  return props.activeSources || []
}

// 安全富文本渲染：转义 HTML + 解析 **加粗** / *斜体* + 将 [n] 渲染为可交互的溯源引用按钮
function render(text, msg) {
  const msgSources = getMsgSources(msg)
  return String(text || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^\w*])\*([^*\n]+?)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/\[(\d+)\]/g, (_, numStr) => {
      const idx = Number(numStr) - 1
      const src = msgSources[idx]
      const tip = src
        ? `点击定位原文 · ${src.source}\n${(src.quote || '').slice(0, 90)}`
        : `点击查看第 ${numStr} 条原文出处`
      return `<button type="button" class="cite" data-cite-idx="${idx}" title="${escapeAttr(tip)}">[${numStr}]</button>`
    })
}

function onBodyClick(e, msgIndex) {
  const btn = e.target?.closest?.('.cite')
  if (!btn) return
  const citeIndex = Number(btn.getAttribute('data-cite-idx'))
  if (!Number.isNaN(citeIndex) && citeIndex >= 0) {
    emit('focus-cite', { msgIndex, citeIndex })
  }
}
</script>

<template>
  <main class="chat">
    <div ref="scrollEl" class="chat-scroll">
      <div v-if="showWelcome" class="welcome">
        <div class="welcome-seal">典</div>
        <h2>试试问我关于四大名著的任何问题</h2>
        <p>我会从《三国演义》《红楼梦》《水浒传》《西游记》原著中检索相关段落，再组织成答案，并附上可点击核对的原文出处。</p>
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
          <div class="avatar">{{ m.role === 'user' ? '我' : '典' }}</div>
          <div class="bubble">
            <div class="msg-meta">{{ m.role === 'user' ? '你' : '名著智库' }}</div>
            <div
              class="msg-body"
              v-html="render(m.text, m)"
              @click="onBodyClick($event, i)"
            ></div>
            <div v-if="m.role === 'assistant' && m.sources?.length" class="msg-sources">
              <span class="msg-sources-label">原文出处</span>
              <button
                v-for="(src, sIdx) in m.sources"
                :key="src.id + '-' + sIdx"
                type="button"
                class="msg-source-chip"
                :title="src.quote"
                @click="emit('focus-cite', { msgIndex: i, citeIndex: sIdx })"
              >
                [{{ sIdx + 1 }}] {{ src.book ? src.book + ' · ' : '' }}{{ src.source.split('·')[0].trim() }}
              </button>
            </div>
          </div>
        </div>
        <div v-if="thinking" class="msg assistant">
          <div class="avatar">典</div>
          <div class="bubble typing">
            <span></span><span></span><span></span>
            正在检索原著…
          </div>
        </div>
      </div>
    </div>

    <div class="composer">
      <div class="composer-tools">
        <span class="tool-label">典籍</span>
        <button
          v-for="b in bookOptions"
          :key="b"
          :class="['chip', { active: selectedBook === b }]"
          @click="selectBook(b)"
        >
          {{ b === '全部' ? '全部典籍' : b }}
        </button>
        <span class="composer-tools-sep"></span>
        <span class="tool-label">优先人物</span>
        <button
          v-for="fig in figureOptions"
          :key="fig"
          :class="['chip', { active: selectedFigure === fig }]"
          @click="emit('update:selectedFigure', fig)"
        >
          {{ fig }}
        </button>
        <span v-if="selectedFigure !== '全部'" class="figure-active-tip">
          当前优先检索：<strong>{{ selectedFigure }}</strong>
          <button type="button" class="text-link" @click="emit('update:selectedFigure', '全部')">恢复全部</button>
        </span>
      </div>
      <div class="composer-row">
        <textarea
          :value="draft"
          rows="2"
          :placeholder="busy ? '正在生成回答，请稍候…' : '例如：诸葛亮为什么要北伐？或：林黛玉为什么葬花？'"
          @input="emit('update:draft', $event.target.value)"
          @keydown="onKeydown"
        ></textarea>
        <button
          class="send"
          :disabled="!draft.trim() || busy"
          @click="emit('send', draft)"
        >
          {{ busy ? '生成中…' : '发送' }}
          <svg v-if="!busy" viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6" /></svg>
        </button>
      </div>
      <div v-if="busyNotice" class="busy-notice">{{ busyNotice }}</div>
      <div class="composer-hint">按 Enter 发送 · Shift + Enter 换行 · 点击回答中的 [1] 等引用标签可直接定位右侧原文</div>
    </div>
  </main>
</template>
