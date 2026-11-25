<script setup>
import { ref, computed, watch, onMounted, onUnmounted } from 'vue'
import AppSidebar from '../components/AppSidebar.vue'
import ChatPanel from '../components/ChatPanel.vue'
import SourcePanel from '../components/SourcePanel.vue'

const props = defineProps({
  pendingPayload: { type: Object, default: null }
})

const suggestedQuestions = [
  '诸葛亮为什么要六出祁山？',
  '林黛玉为什么要在芒种节葬花？',
  '赤壁之战曹操为何败走华容道？',
  '贾雨村为什么看了护官符就乱判葫芦案？'
]

const activeConvId = ref('')
const convList = ref([])
const messagesMap = ref({})
const sourcesMap = ref({})
const figuresMap = ref({})
const thinkingMap = ref({})
const streamingMap = ref({})
const selectedBook = ref('全部')
const selectedFigure = ref('全部')
const draft = ref('')
const highlightedSourceIndex = ref(-1)
const highlightSeq = ref(0)
const kbInfo = ref({
  docsCount: 4,
  docNames: ['三国演义', '红楼梦', '水浒传', '西游记'],
  chunks: 0,
  totalSize: '加载中…'
})

const controllers = new Map()
let lastHandledSeq = 0

function getClientId() {
  const KEY = 'sanguo_client_id'
  try {
    let cid = localStorage.getItem(KEY)
    if (!cid || !/^[A-Za-z0-9_-]{8,64}$/.test(cid)) {
      cid =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : 'u_' + Date.now() + '_' + Math.random().toString(36).slice(2, 10)
      localStorage.setItem(KEY, cid)
    }
    return cid
  } catch {
    return 'u_' + Date.now() + '_' + Math.random().toString(36).slice(2, 10)
  }
}

const currentMessages = computed(() => messagesMap.value[activeConvId.value] || [])
const currentSources = computed(() => sourcesMap.value[activeConvId.value] || [])
const currentFigures = computed(() => figuresMap.value[activeConvId.value] || [])
const isCurrentThinking = computed(() => Boolean(thinkingMap.value[activeConvId.value]))
const isCurrentBusy = computed(() =>
  Boolean(thinkingMap.value[activeConvId.value] || streamingMap.value[activeConvId.value])
)

function startNew() {
  // 防止连续点击“新建对话”堆积多个空会话：如果已有空会话则直接切换过去
  const existingEmpty = convList.value.find(
    (c) => (messagesMap.value[c.id] || []).length === 0 && !streamingMap.value[c.id]
  )
  if (existingEmpty) {
    activeConvId.value = existingEmpty.id
    highlightedSourceIndex.value = -1
    draft.value = ''
    return existingEmpty.id
  }

  const id = 'c' + Date.now() + '-' + Math.random().toString(36).slice(2, 6)
  convList.value.unshift({ id, title: '新的对话', time: '刚刚' })
  messagesMap.value[id] = []
  sourcesMap.value[id] = []
  figuresMap.value[id] = []
  activeConvId.value = id
  highlightedSourceIndex.value = -1
  draft.value = ''
  return id
}

function selectConv(id) {
  activeConvId.value = id
  highlightedSourceIndex.value = -1
}

async function deleteConv(id) {
  const ctrl = controllers.get(id)
  if (ctrl) {
    ctrl.abort()
    controllers.delete(id)
  }
  convList.value = convList.value.filter((c) => c.id !== id)
  delete messagesMap.value[id]
  delete sourcesMap.value[id]
  delete figuresMap.value[id]
  setThinking(id, false)
  setStreaming(id, false)

  if (activeConvId.value === id) {
    highlightedSourceIndex.value = -1
    if (convList.value.length) {
      activeConvId.value = convList.value[0].id
    } else {
      activeConvId.value = ''
      startNew()
    }
  }

  try {
    await fetch(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers: { 'X-Client-Id': getClientId() }
    })
  } catch {
    // 本地已移除，忽略网络异常
  }
}

function handleFocusCite({ msgIndex, citeIndex }) {
  const id = activeConvId.value
  const msgs = messagesMap.value[id] || []
  const msg = msgs[msgIndex]
  if (msg && Array.isArray(msg.sources) && msg.sources.length) {
    sourcesMap.value[id] = msg.sources
    if (Array.isArray(msg.figures)) {
      figuresMap.value[id] = msg.figures
    }
  }
  highlightedSourceIndex.value = citeIndex
  highlightSeq.value++
}

async function persistConversation(id) {
  const conv = convList.value.find((c) => c.id === id)
  if (!conv) return
  const msgs = messagesMap.value[id] || []
  if (!msgs.length) return
  try {
    await fetch(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        'X-Client-Id': getClientId()
      },
      body: JSON.stringify({
        id,
        title: conv.title,
        time: conv.time || '刚刚',
        messages: msgs,
        sources: sourcesMap.value[id] || [],
        figures: figuresMap.value[id] || []
      })
    })
  } catch {
    // 忽略持久化网络异常，不影响当前会话体验
  }
}

async function loadInitialData() {
  try {
    const [convResp, statsResp] = await Promise.all([
      fetch('/api/conversations', {
        headers: { 'X-Client-Id': getClientId() }
      }),
      fetch('/api/stats')
    ])

    if (statsResp.ok) {
      const s = await statsResp.json()
      kbInfo.value = {
        docsCount: s.docs_count || 1,
        docNames: Array.isArray(s.doc_names) ? s.doc_names : [],
        chunks: s.chunks || 0,
        totalSize: s.total_size || '—'
      }
    }

    if (convResp.ok) {
      const data = await convResp.json()
      const saved = Array.isArray(data.conversations) ? data.conversations : []
      if (saved.length && !activeConvId.value) {
        convList.value = saved.map((c) => ({
          id: c.id,
          title: c.title || '历史对话',
          time: c.updated_at || c.time || '已保存'
        }))
        for (const c of saved) {
          messagesMap.value[c.id] = Array.isArray(c.messages) ? c.messages : []
          sourcesMap.value[c.id] = Array.isArray(c.sources) ? c.sources : []
          figuresMap.value[c.id] = Array.isArray(c.figures) ? c.figures : []
        }
        activeConvId.value = saved[0].id
      }
    }
  } catch {
    // 后端暂不可达时仍允许创建空会话
  }

  if (!activeConvId.value) {
    startNew()
  }
}

onMounted(loadInitialData)

function setThinking(id, value) {
  const next = { ...thinkingMap.value }
  if (value) next[id] = true
  else delete next[id]
  thinkingMap.value = next
}

function setStreaming(id, value) {
  const next = { ...streamingMap.value }
  if (value) next[id] = true
  else delete next[id]
  streamingMap.value = next
}

async function ask(text) {
  const q = String(text || '').trim()
  if (!activeConvId.value) startNew()
  const id = activeConvId.value
  if (!q || thinkingMap.value[id] || streamingMap.value[id]) return

  if (!messagesMap.value[id]) messagesMap.value[id] = []
  const historySnapshot = messagesMap.value[id].slice(-6).map((m) => ({
    role: m.role,
    text: m.text
  }))

  messagesMap.value[id].push({ role: 'user', text: q })

  const conv = convList.value.find((c) => c.id === id)
  if (conv && conv.title === '新的对话') {
    conv.title = q.length > 14 ? q.slice(0, 14) + '…' : q
  }

  draft.value = ''
  sourcesMap.value[id] = []
  figuresMap.value[id] = []
  highlightedSourceIndex.value = -1
  setThinking(id, true)
  setStreaming(id, true)

  const bookSnapshot = selectedBook.value
  const figureSnapshot = selectedFigure.value
  const controller = new AbortController()
  controllers.set(id, controller)

  let pendingSources = []
  let pendingFigures = []
  let assistantMsg = null
  const ensureAssistantMsg = () => {
    if (!assistantMsg) {
      messagesMap.value[id].push({
        role: 'assistant',
        text: '',
        sources: pendingSources,
        figures: pendingFigures
      })
      assistantMsg = messagesMap.value[id][messagesMap.value[id].length - 1]
      setThinking(id, false)
    }
    return assistantMsg
  }

  try {
    const resp = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: q,
        book: bookSnapshot,
        figure: figureSnapshot,
        history: historySnapshot
      }),
      signal: controller.signal
    })

    if (!resp.ok || !resp.body) {
      throw new Error(`服务响应异常 (${resp.status})`)
    }

    const reader = resp.body.getReader()
    const decoder = new TextDecoder('utf-8')
    let buffer = ''

    const handleBlock = (rawBlock) => {
      const lines = rawBlock.split(/\r?\n/)
      let eventName = 'message'
      const dataLines = []
      for (const line of lines) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim()
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim())
        }
      }
      if (!dataLines.length) return
      let payload
      try {
        payload = JSON.parse(dataLines.join('\n'))
      } catch {
        return
      }

      if (eventName === 'sources') {
        pendingSources = Array.isArray(payload.sources) ? payload.sources : []
        pendingFigures = Array.isArray(payload.figures) ? payload.figures : []
        sourcesMap.value[id] = pendingSources
        figuresMap.value[id] = pendingFigures
        if (assistantMsg) {
          assistantMsg.sources = pendingSources
          assistantMsg.figures = pendingFigures
        }
      } else if (eventName === 'delta') {
        const msg = ensureAssistantMsg()
        msg.text += payload.content || ''
      } else if (eventName === 'error') {
        const msg = ensureAssistantMsg()
        msg.text += (msg.text ? '\n\n' : '') + `（检索或生成出错：${payload.message || '未知错误'}）`
      }
    }

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const parts = buffer.split(/\r?\n\r?\n/)
      buffer = parts.pop() || ''
      for (const part of parts) {
        if (part.trim()) handleBlock(part)
      }
    }
    if (buffer.trim()) {
      handleBlock(buffer)
    }

    if (!assistantMsg) {
      messagesMap.value[id].push({
        role: 'assistant',
        text: '未能获取到回答内容，请稍后再试。',
        sources: pendingSources,
        figures: pendingFigures
      })
    }

    await persistConversation(id)
  } catch (err) {
    if (err.name !== 'AbortError') {
      const msg = ensureAssistantMsg()
      msg.text = `连接 RAG 后端失败：${err.message}。请确认 FastAPI 服务已启动。`
    }
  } finally {
    controllers.delete(id)
    setThinking(id, false)
    setStreaming(id, false)
  }
}

watch(
  () => props.pendingPayload,
  (payload) => {
    if (!payload || payload.seq === lastHandledSeq) return
    lastHandledSeq = payload.seq
    if (payload.figure) {
      selectedBook.value = payload.book || '全部'
      selectedFigure.value = payload.figure
      startNew()
      const bookScope = payload.book ? `《${payload.book}》` : '原著'
      draft.value = `介绍一下${payload.figure}在${bookScope}中的关键情节`
    }
    if (payload.question) {
      selectedBook.value = payload.book || '全部'
      selectedFigure.value = '全部'
      startNew()
      ask(payload.question)
    }
  },
  { immediate: true }
)

onUnmounted(() => {
  controllers.forEach((c) => c.abort())
  controllers.clear()
})
</script>

<template>
  <div class="chat-shell">
    <div class="chat-body">
      <AppSidebar
        :conversations="convList"
        :active-id="activeConvId"
        :kb-info="kbInfo"
        @new="startNew"
        @select="selectConv"
        @delete="deleteConv"
      />
      <ChatPanel
        :messages="currentMessages"
        :draft="draft"
        :thinking="isCurrentThinking"
        :busy="isCurrentBusy"
        :selected-book="selectedBook"
        :selected-figure="selectedFigure"
        :suggestions="suggestedQuestions"
        :active-sources="currentSources"
        @update:draft="draft = $event"
        @update:selected-book="selectedBook = $event"
        @update:selected-figure="selectedFigure = $event"
        @send="ask"
        @pick="draft = $event"
        @focus-cite="handleFocusCite"
      />
      <SourcePanel
        :sources="currentSources"
        :figures="currentFigures"
        :active-book="selectedBook"
        :active-figure="selectedFigure"
        :highlighted-index="highlightedSourceIndex"
        :highlight-seq="highlightSeq"
      />
    </div>
  </div>
</template>
