<script setup>
import { ref, computed, watch, onMounted } from 'vue'

defineEmits(['go'])

const step = ref(1)

const steps = [
  { n: 1, title: '原始语料', tip: '原著选段或自定义' },
  { n: 2, title: '交互切片', tip: '调参数与手动编辑' },
  { n: 3, title: '百炼向量化', tip: '1024 维真实向量' },
  { n: 4, title: '提出问题', tip: '问题实时向量编码' },
  { n: 5, title: '相似度检索', tip: '真实余弦相似度' },
  { n: 6, title: '重排筛选', tip: '排序与手动勾选' },
  { n: 7, title: '百炼生成', tip: 'Qwen 实时溯源回答' }
]

const PROMPT_PRESETS = {
  strict: '请严格依据提供的原著原文切片回答问题，不得编造；每条结论后用 [切片编号]（如 [C-001]）标明出处。',
  brief: '请严格依据提供的原著原文切片，用 2~4 条精简要点（每条不超过 50 字）作答，每条结尾用 [切片编号]（如 [C-001]）标明出处。'
}

const current = computed(() => steps[step.value - 1])

// ===== Step 1: 从后端真实《三国演义》语料加载预设 =====
const corpusPresets = ref([])
const loadingPresets = ref(true)
const activePresetId = ref('')
const rawText = ref('')
const currentChapter = ref('')

// ===== Step 2: 切片参数与手动编辑状态 =====
const splitMode = ref('fixed') // 'fixed' | 'sentence' | 'paragraph'
const chunkSize = ref(160)
const chunkOverlap = ref(32)
const customChunks = ref([])
const hasManualEdit = ref(false)
const selectedChunkId = ref('')

// ===== Step 3/4/5: 真实百炼向量状态 =====
const question = ref('')
const embedLoading = ref(false)
const embedError = ref('')
const embedModel = ref('text-embedding-v3')
const embedDim = ref(1024)
const embedMap = ref({}) // id -> { vec12, head5, dim, sim }
const questionVec12 = ref(Array(12).fill(0.15))
const questionHead5 = ref([])
const questionKeywords = ref([])
const lastEmbedSig = ref('')

// ===== Step 5: 检索参数 =====
const topK = ref(3)
const threshold = ref(0.35)

// ===== Step 6: 重排序与手动勾选状态 =====
const excludedIds = ref(new Set())
const customOrder = ref([])

// ===== Step 7: 百炼 Qwen 真实生成状态 =====
const systemPrompt = ref(PROMPT_PRESETS.strict)
const answerStyle = ref('strict') // 'strict' | 'brief'
const highlightedCite = ref('')
const genLoading = ref(false)
const genError = ref('')
const genModel = ref('qwen3.7-plus')
const genAnswer = ref('')
const lastGenSig = ref('')

watch(chunkSize, (val) => {
  const maxOverlap = Math.max(0, Math.floor(val * 0.5))
  if (chunkOverlap.value > maxOverlap) {
    chunkOverlap.value = maxOverlap
  }
})

function buildChunks(text, mode, size, overlap) {
  const cleaned = String(text || '').replace(/\r\n/g, '\n').trim()
  if (!cleaned) return []

  const results = []
  const safeSize = Math.max(40, Number(size) || 120)
  const safeOverlap =
    mode === 'paragraph'
      ? 0
      : Math.min(Math.max(0, Number(overlap) || 0), Math.floor(safeSize * 0.5))

  if (mode === 'paragraph') {
    const paras = cleaned.split(/\n+/).map((p) => p.trim()).filter(Boolean)
    paras.forEach((p, idx) => {
      results.push({
        id: `C-${String(idx + 1).padStart(3, '0')}`,
        text: p,
        overlapLen: 0,
        chapter: currentChapter.value
      })
    })
    return results
  }

  if (mode === 'sentence') {
    const sentences = cleaned.replace(/\n+/g, '').match(/[^。！？；]+[。！？；]?/g) || [cleaned]
    let buf = ''
    let prevTail = ''
    let idx = 1
    for (const s of sentences) {
      if (buf.length + s.length > safeSize && buf.length > 0) {
        results.push({
          id: `C-${String(idx++).padStart(3, '0')}`,
          text: buf,
          overlapLen: prevTail.length,
          chapter: currentChapter.value
        })
        prevTail = safeOverlap > 0 ? buf.slice(-safeOverlap) : ''
        buf = prevTail + s
      } else {
        buf += s
      }
    }
    if (buf.trim()) {
      results.push({
        id: `C-${String(idx++).padStart(3, '0')}`,
        text: buf,
        overlapLen: prevTail.length,
        chapter: currentChapter.value
      })
    }
    return results
  }

  const flat = cleaned.replace(/\n+/g, '')
  const stepLen = Math.max(20, safeSize - safeOverlap)
  let start = 0
  let idx = 1
  while (start < flat.length) {
    const end = Math.min(flat.length, start + safeSize)
    const slice = flat.slice(start, end)
    results.push({
      id: `C-${String(idx++).padStart(3, '0')}`,
      text: slice,
      overlapLen: start === 0 ? 0 : Math.min(safeOverlap, slice.length),
      chapter: currentChapter.value
    })
    if (end >= flat.length) break
    start += stepLen
  }
  return results
}

function recomputeChunks() {
  customChunks.value = buildChunks(rawText.value, splitMode.value, chunkSize.value, chunkOverlap.value)
  hasManualEdit.value = false
  excludedIds.value = new Set()
  customOrder.value = []
  selectedChunkId.value = customChunks.value[0]?.id || ''
  lastEmbedSig.value = ''
  lastGenSig.value = ''
}

watch([rawText, splitMode, chunkSize, chunkOverlap], recomputeChunks)

function removeChunk(id) {
  customChunks.value = customChunks.value
    .filter((c) => c.id !== id)
    .map((c, i) => ({ ...c, id: `C-${String(i + 1).padStart(3, '0')}` }))
  hasManualEdit.value = true
  excludedIds.value = new Set()
  customOrder.value = []
  lastEmbedSig.value = ''
  lastGenSig.value = ''
}

function mergeWithPrev(index) {
  if (index <= 0 || index >= customChunks.value.length) return
  const list = customChunks.value.map((c) => ({ ...c }))
  const prev = list[index - 1]
  const curr = list[index]
  const appendPart = curr.overlapLen > 0 ? curr.text.slice(curr.overlapLen) : curr.text
  prev.text = prev.text + appendPart
  list.splice(index, 1)
  customChunks.value = list.map((c, i) => ({ ...c, id: `C-${String(i + 1).padStart(3, '0')}` }))
  hasManualEdit.value = true
  excludedIds.value = new Set()
  customOrder.value = []
  lastEmbedSig.value = ''
  lastGenSig.value = ''
}

function selectPreset(preset) {
  if (!preset) return
  activePresetId.value = preset.id
  rawText.value = preset.text
  currentChapter.value = preset.chapter
  question.value = preset.question
}

async function loadPresets() {
  loadingPresets.value = true
  try {
    const resp = await fetch('/api/playground/presets')
    if (!resp.ok) throw new Error('HTTP ' + resp.status)
    const data = await resp.json()
    const list = Array.isArray(data.presets) ? data.presets : []
    corpusPresets.value = list
    if (list.length) {
      selectPreset(list[0])
    }
  } catch (err) {
    embedError.value = `无法从后端加载原著语料：${err.message}`
  } finally {
    loadingPresets.value = false
  }
}

onMounted(loadPresets)

function currentEmbedSig() {
  return JSON.stringify({
    q: question.value.trim(),
    c: customChunks.value.map((x) => [x.id, x.text])
  })
}

async function runRealEmbed(force = false) {
  if (!customChunks.value.length) return
  const sig = currentEmbedSig()
  if (!force && sig === lastEmbedSig.value) return

  embedLoading.value = true
  embedError.value = ''
  try {
    const resp = await fetch('/api/playground/embed', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        chunks: customChunks.value.map((c) => ({ id: c.id, text: c.text })),
        question: question.value
      })
    })
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`)

    embedModel.value = data.model || 'text-embedding-v3'
    embedDim.value = data.dim || 1024
    questionVec12.value = Array.isArray(data.question_vec12) ? data.question_vec12 : Array(12).fill(0.15)
    questionHead5.value = Array.isArray(data.question_head5) ? data.question_head5 : []
    questionKeywords.value = Array.isArray(data.question_keywords) ? data.question_keywords : []

    const nextMap = {}
    for (const item of data.chunks || []) {
      nextMap[item.id] = item
    }
    embedMap.value = nextMap
    lastEmbedSig.value = sig
  } catch (err) {
    embedError.value = `真实向量化失败：${err.message}`
  } finally {
    embedLoading.value = false
  }
}

const chunksWithVec = computed(() =>
  customChunks.value.map((c) => {
    const info = embedMap.value[c.id]
    return {
      ...c,
      size: c.text.length,
      vec: info?.vec12 || Array(12).fill(0.15),
      head5: info?.head5 || [],
      sim: typeof info?.sim === 'number' ? info.sim : 0
    }
  })
)

const scoredChunks = computed(() =>
  [...chunksWithVec.value].sort((a, b) => b.sim - a.sim)
)

const retrievedChunks = computed(() =>
  scoredChunks.value.filter((c) => c.sim >= threshold.value).slice(0, topK.value)
)

watch(
  retrievedChunks,
  (list) => {
    const ids = list.map((c) => c.id)
    const keptOrder = customOrder.value.filter((id) => ids.includes(id))
    const newIds = ids.filter((id) => !keptOrder.includes(id))
    customOrder.value = [...keptOrder, ...newIds]
  },
  { immediate: true }
)

const rerankedCandidates = computed(() => {
  const map = new Map(retrievedChunks.value.map((c) => [c.id, c]))
  return customOrder.value.map((id) => map.get(id)).filter(Boolean)
})

const finalContextChunks = computed(() =>
  rerankedCandidates.value.filter((c) => !excludedIds.value.has(c.id))
)

const totalContextChars = computed(() =>
  finalContextChunks.value.reduce((sum, c) => sum + c.size, 0)
)

// ===== 步骤前置校验（防止空语料/0召回/0上下文一路推进到生成）=====
const stepBlockReason = computed(() => {
  if (rawText.value.trim().length < 20) {
    return '请先在第 1 步输入至少 20 字的原文语料，再继续后续步骤。'
  }
  if (step.value >= 2 && chunksWithVec.value.length === 0) {
    return '当前没有任何有效切片，请先在第 1~2 步准备原文并切分。'
  }
  if (step.value === 4 && !question.value.trim()) {
    return '请先输入一个具体问题，再进入相似度检索。'
  }
  if (step.value === 5 && !embedLoading.value && retrievedChunks.value.length === 0) {
    return '当前相似度阈值下未命中任何切片，请先调低阈值后再进入下一步。'
  }
  if (step.value === 6 && finalContextChunks.value.length === 0) {
    return '请至少勾选保留 1 条上下文切片，才能进入第 7 步生成回答。'
  }
  return ''
})

function isStepReachable(targetStep) {
  if (targetStep <= 1) return true
  if (rawText.value.trim().length < 20) return false
  if (targetStep >= 3 && chunksWithVec.value.length === 0) return false
  if (targetStep >= 5 && !question.value.trim()) return false
  if (targetStep >= 6 && step.value >= 5 && !embedLoading.value && retrievedChunks.value.length === 0) {
    return false
  }
  if (targetStep >= 7 && step.value >= 6 && finalContextChunks.value.length === 0) {
    return false
  }
  return true
}

const canGoNext = computed(() => {
  if (step.value >= steps.length) return false
  if (stepBlockReason.value) return false
  return isStepReachable(step.value + 1)
})

function toggleInclude(id) {
  const next = new Set(excludedIds.value)
  if (next.has(id)) next.delete(id)
  else next.add(id)
  excludedIds.value = next
  lastGenSig.value = ''
}

function moveOrder(index, delta) {
  const target = index + delta
  if (target < 0 || target >= customOrder.value.length) return
  const arr = [...customOrder.value]
  ;[arr[index], arr[target]] = [arr[target], arr[index]]
  customOrder.value = arr
  lastGenSig.value = ''
}

function applyStylePreset(style) {
  answerStyle.value = style
  systemPrompt.value = PROMPT_PRESETS[style] || PROMPT_PRESETS.strict
  lastGenSig.value = ''
  if (step.value === 7) {
    runRealGenerate(true)
  }
}

function currentGenSig() {
  return JSON.stringify({
    q: question.value.trim(),
    s: systemPrompt.value.trim(),
    c: finalContextChunks.value.map((x) => x.id)
  })
}

async function runRealGenerate(force = false) {
  if (!finalContextChunks.value.length || !question.value.trim()) {
    genAnswer.value = ''
    return
  }
  const sig = currentGenSig()
  if (!force && sig === lastGenSig.value && genAnswer.value) return

  genLoading.value = true
  genError.value = ''
  try {
    const resp = await fetch('/api/playground/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: question.value,
        chunks: finalContextChunks.value.map((c) => ({ id: c.id, text: c.text })),
        system_prompt: systemPrompt.value,
        style: answerStyle.value
      })
    })
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`)

    genModel.value = data.model || 'qwen3.7-plus'
    genAnswer.value = data.answer || ''
    lastGenSig.value = sig
  } catch (err) {
    genError.value = `大模型生成失败：${err.message}`
  } finally {
    genLoading.value = false
  }
}

watch(step, async (n) => {
  if (n >= 3 && n <= 6) {
    await runRealEmbed(false)
  } else if (n === 7) {
    await runRealEmbed(false)
    await runRealGenerate(false)
  }
})

let qTimer = null
watch(question, () => {
  lastEmbedSig.value = ''
  lastGenSig.value = ''
  if (step.value === 4 || step.value === 5) {
    clearTimeout(qTimer)
    qTimer = setTimeout(() => runRealEmbed(false), 600)
  }
})

// 与智能问答页保持一致的安全 Markdown 渲染 + 内联可点击 [C-001] 切片高亮
function renderAnswerHtml(raw) {
  return String(raw || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^\w*])\*([^*\n]+?)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/\[(C-\d{3})\]/g, (_, cid) => {
      return `<button type="button" class="answer-cite" data-cite="${cid}" title="点击定位左侧原文切片 ${cid}">[${cid}]</button>`
    })
}

const renderedAnswerLines = computed(() => {
  if (!genAnswer.value) return []
  return genAnswer.value
    .split(/\n+/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line, idx) => ({
      idx,
      html: renderAnswerHtml(line)
    }))
})

function onAnswerInteraction(e, mode) {
  const btn = e.target?.closest?.('[data-cite]')
  if (!btn) return
  const cid = btn.getAttribute('data-cite')
  if (!cid) return
  if (mode === 'enter') highlightedCite.value = cid
  else if (mode === 'leave') highlightedCite.value = ''
  else if (mode === 'click') highlightedCite.value = highlightedCite.value === cid ? '' : cid
}

const activePreset = computed(
  () => corpusPresets.value.find((p) => p.id === activePresetId.value) || corpusPresets.value[0] || { suggestions: [], text: '' }
)

function go(n) {
  if (!isStepReachable(n)) return
  step.value = n
}
function next() {
  if (canGoNext.value) step.value++
}
function prev() {
  if (step.value > 1) step.value--
}
function resetAll() {
  if (corpusPresets.value.length) selectPreset(corpusPresets.value[0])
  splitMode.value = 'fixed'
  chunkSize.value = 160
  chunkOverlap.value = 32
  topK.value = 3
  threshold.value = 0.35
  answerStyle.value = 'strict'
  systemPrompt.value = PROMPT_PRESETS.strict
  genAnswer.value = ''
  lastEmbedSig.value = ''
  lastGenSig.value = ''
  step.value = 1
}

function barColor(sim) {
  return sim >= threshold.value ? 'var(--cinnabar)' : sim >= 0.25 ? 'var(--gold)' : '#c9c2b5'
}
</script>

<template>
  <div class="page flow-page">
    <div class="page-wrap">
      <!-- 页头 -->
      <div class="page-head">
        <div>
          <div class="eyebrow">REAL RAG PLAYGROUND</div>
          <h1>RAG 实时实验台</h1>
          <p>语料取自真实《三国演义》《红楼梦》知识库，向量化调用百炼 {{ embedModel }}（{{ embedDim }} 维），回答由百炼 {{ genModel }} 实时生成。</p>
        </div>
        <div class="flow-actions">
          <button class="btn-ghost" @click="resetAll">重置全部参数</button>
          <button class="btn-primary" @click="$emit('go', 'chat')">进入智能问答</button>
        </div>
      </div>

      <!-- 实时参数摘要条 -->
      <div class="lab-summary">
        <div><span>当前语料</span><strong>{{ rawText.length }} 字</strong></div>
        <div><span>切片数量</span><strong>{{ chunksWithVec.length }} 片</strong></div>
        <div><span>切片配置</span><strong>{{ splitMode === 'fixed' ? '固定字数' : splitMode === 'sentence' ? '按句切分' : '按段切分' }} · {{ chunkSize }}/{{ chunkOverlap }}</strong></div>
        <div><span>召回命中</span><strong>{{ retrievedChunks.length }} / {{ chunksWithVec.length }}</strong></div>
        <div><span>送入模型</span><strong>{{ finalContextChunks.length }} 片（约 {{ totalContextChars }} 字）</strong></div>
      </div>

      <!-- 步骤条 -->
      <div class="flow-steps">
        <button
          v-for="s in steps"
          :key="s.n"
          :disabled="!isStepReachable(s.n)"
          :class="['flow-step', { active: step === s.n, done: step > s.n }]"
          @click="go(s.n)"
        >
          <span class="flow-step-n">{{ step > s.n ? '✓' : s.n }}</span>
          <span class="flow-step-title">{{ s.title }}</span>
          <span class="flow-step-tip">{{ s.tip }}</span>
        </button>
      </div>

      <!-- 当前步骤说明 -->
      <div class="flow-intro">
        <div class="flow-intro-badge">第 {{ step }} 步 / 共 7 步</div>
        <h2>{{ current.title }}</h2>
        <p v-if="step === 1">从后端已索引的《三国演义》《红楼梦》原著中选取真实回目段落，或直接编辑/粘贴任意文本作为实验语料（至少 20 字）。</p>
        <p v-if="step === 2">拖动滑块实时改变切片大小与重叠字数，淡金色高亮即为与上一片的重叠部分；你也可以手动合并或删除任意切片。</p>
        <p v-if="step === 3">调用阿里云百炼 {{ embedModel }} 为当前 {{ chunksWithVec.length }} 个切片实时生成真实 {{ embedDim }} 维向量（色块展示 12 段能量分布，下方附前 3 维真实浮点值）。</p>
        <p v-if="step === 4">自由修改问题或点选推荐问题，调用同一个百炼 Embedding 模型将其编码为 {{ embedDim }} 维向量。</p>
        <p v-if="step === 5">基于真实 {{ embedDim }} 维向量的余弦相似度排序，调节阈值与 Top-K 观察召回变化。</p>
        <p v-if="step === 6">在真实召回结果中调整上下文优先级（上移/下移），或手动勾选/剔除不想送进大模型的片段。</p>
        <p v-if="step === 7">左侧为严格一致发送给模型的完整 Prompt（含可自由编辑的 System 指令），右侧由百炼 {{ genModel }} 实时生成回答；点击引用标签可定位左侧对应切片。</p>
      </div>

      <!-- ===== 步骤内容 ===== -->
      <div class="flow-stage">
        <!-- 1 原始语料 -->
        <div v-if="step === 1" class="stage-grid stage-1">
          <div class="stage-card">
            <div class="stage-card-title">选择真实原著语料</div>
            <div v-if="loadingPresets" class="empty-tip">正在从已索引语料库加载原著选段…</div>
            <div v-else class="preset-list">
              <button
                v-for="p in corpusPresets"
                :key="p.id"
                :class="['preset-btn', { active: activePresetId === p.id }]"
                @click="selectPreset(p)"
              >
                <div class="preset-btn-head">
                  <strong>{{ p.name }}</strong>
                  <span v-if="p.book" class="preset-book-tag">{{ p.book }}</span>
                </div>
                <small>{{ p.chapter }} · {{ p.text.length }} 字</small>
              </button>
            </div>
            <div class="stage-note">提示：这些段落直接读取自后端已索引的原著语料库，你也可以直接在右侧编辑或粘贴任意文本。</div>
          </div>
          <div class="stage-card">
            <div class="stage-card-head">
              <span class="stage-card-title">可编辑原文（{{ rawText.length }} 字 · {{ rawText.split(/\n+/).filter(Boolean).length }} 段）</span>
              <button v-if="activePreset.text" class="text-link" @click="rawText = activePreset.text">恢复当前原著段</button>
            </div>
            <textarea
              v-model="rawText"
              class="raw-editor"
              rows="11"
              placeholder="在这里输入或粘贴原著原文段落（至少 20 字）…"
            ></textarea>
          </div>
        </div>

        <!-- 2 交互切片 -->
        <div v-if="step === 2" class="stage-grid stage-2-lab">
          <div class="stage-card param-panel">
            <div class="stage-card-head">
              <span class="stage-card-title">切片参数控制台</span>
              <button v-if="hasManualEdit" class="text-link" @click="recomputeChunks">恢复自动切分</button>
            </div>

            <div class="param-group">
              <label>切分策略</label>
              <div class="seg-btns">
                <button :class="{ active: splitMode === 'fixed' }" @click="splitMode = 'fixed'">固定字数</button>
                <button :class="{ active: splitMode === 'sentence' }" @click="splitMode = 'sentence'">按句边界</button>
                <button :class="{ active: splitMode === 'paragraph' }" @click="splitMode = 'paragraph'">按自然段</button>
              </div>
            </div>

            <div class="param-group" :class="{ disabled: splitMode === 'paragraph' }">
              <div class="param-label-row">
                <label>切片大小（Chunk Size）</label>
                <strong>{{ chunkSize }} 字</strong>
              </div>
              <input
                v-model.number="chunkSize"
                type="range"
                min="80"
                max="360"
                step="10"
                :disabled="splitMode === 'paragraph'"
              />
              <div class="range-scale"><span>80 字（更细）</span><span>360 字（更完整）</span></div>
            </div>

            <div class="param-group" :class="{ disabled: splitMode === 'paragraph' }">
              <div class="param-label-row">
                <label>片段重叠（Overlap）</label>
                <strong>{{ splitMode === 'paragraph' ? 0 : chunkOverlap }} 字</strong>
              </div>
              <input
                v-model.number="chunkOverlap"
                type="range"
                min="0"
                :max="Math.floor(chunkSize * 0.5)"
                step="4"
                :disabled="splitMode === 'paragraph'"
              />
              <div class="range-scale"><span>0 字（无重叠）</span><span>{{ Math.floor(chunkSize * 0.5) }} 字</span></div>
            </div>

            <div class="stage-note">
              <span class="overlap-legend">淡金高亮</span> 表示与上一片重复保留的上下文重叠区，防止句子在边界被截断丢失语义。
            </div>
          </div>

          <div class="stage-card">
            <div class="stage-card-head">
              <span class="stage-card-title">实时切片结果（共 {{ chunksWithVec.length }} 片）</span>
              <span class="panel-hint">{{ hasManualEdit ? '已手动编辑' : '随参数实时更新' }}</span>
            </div>

            <div v-if="!chunksWithVec.length" class="empty-tip">原文为空，请先在第 1 步输入文本。</div>
            <div v-else class="chunk-list-grid">
              <div
                v-for="(c, idx) in chunksWithVec"
                :key="c.id"
                :class="['chunk-card', { selected: selectedChunkId === c.id }]"
                @click="selectedChunkId = c.id"
              >
                <div class="chunk-top">
                  <span class="chunk-id">{{ c.id }}</span>
                  <div class="chunk-actions">
                    <span class="chunk-size">{{ c.size }} 字</span>
                    <button
                      v-if="idx > 0"
                      class="mini-op"
                      title="合并到上一片"
                      @click.stop="mergeWithPrev(idx)"
                    >
                      合并↑
                    </button>
                    <button
                      v-if="chunksWithVec.length > 1"
                      class="mini-op danger"
                      title="删除此切片"
                      @click.stop="removeChunk(c.id)"
                    >
                      删除
                    </button>
                  </div>
                </div>
                <p>
                  <mark v-if="c.overlapLen > 0" class="overlap-mark">{{ c.text.slice(0, c.overlapLen) }}</mark>{{ c.text.slice(c.overlapLen) }}
                </p>
                <div class="chunk-foot">
                  <span>{{ c.chapter }}</span>
                  <span v-if="c.overlapLen > 0">含 {{ c.overlapLen }} 字重叠</span>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- 3 真实向量化 -->
        <div v-if="step === 3" class="stage-grid stage-3">
          <div v-if="embedLoading" class="empty-tip">正在调用百炼 {{ embedModel }} 计算真实 {{ embedDim }} 维向量…</div>
          <div v-else-if="embedError" class="empty-tip">{{ embedError }}</div>
          <template v-else>
            <div v-for="c in chunksWithVec" :key="c.id" class="vec-row">
              <div class="vec-label">
                <strong>{{ c.id }}</strong>
                <small>{{ c.text.slice(0, 16) }}…</small>
              </div>
              <div class="vec-arrow">→</div>
              <div class="vec-blocks">
                <span
                  v-for="(v, i) in c.vec"
                  :key="i"
                  :title="`分桶 #${i + 1} 能量: ${v.toFixed(2)}`"
                  :style="{ backgroundColor: `rgba(166,58,46,${0.12 + v * 0.85})` }"
                ></span>
              </div>
              <div class="vec-dim">
                {{ embedDim }} 维 · [{{ c.head5.slice(0, 3).join(', ') }}…]
              </div>
            </div>
            <div class="stage-note full">
              以上均为百炼 <strong>{{ embedModel }}</strong> 实时返回的 {{ embedDim }} 维真实浮点数向量（12 色块为 L2 能量分桶可视化，右侧为前 3 维原始坐标）。
              <button class="text-link" style="margin-left: 8px;" @click="runRealEmbed(true)">重新向量化</button>
            </div>
          </template>
        </div>

        <!-- 4 提出问题 -->
        <div v-if="step === 4" class="stage-grid stage-4">
          <div class="question-box">
            <div class="question-label">输入你的问题（调用百炼 {{ embedModel }} 实时编码）</div>
            <input
              v-model="question"
              type="text"
              class="question-input"
              placeholder="例如：诸葛亮为什么要坚持北伐？"
            />
            <div class="quick-qs">
              <button
                v-for="sq in activePreset.suggestions"
                :key="sq"
                :class="['chip', { active: question === sq }]"
                @click="question = sq"
              >
                {{ sq }}
              </button>
            </div>
          </div>
          <div class="question-arrow">
            {{ embedLoading ? '正在调用百炼计算问题向量…' : `↓ 百炼 ${embedModel} 编码为 ${embedDim} 维向量` }}
          </div>
          <div class="question-vec">
            <div class="vec-blocks big">
              <span
                v-for="(v, i) in questionVec12"
                :key="i"
                :title="`分桶 #${i + 1} 能量: ${v.toFixed(2)}`"
                :style="{ backgroundColor: `rgba(166,58,46,${0.12 + v * 0.85})` }"
              ></span>
            </div>
            <div class="vec-dim">
              前 5 维坐标：[{{ questionHead5.join(', ') || '计算中…' }}] · 分词关键词：
              <span v-if="questionKeywords.length">{{ questionKeywords.join('、') }}</span>
              <span v-else>等待输入</span>
            </div>
          </div>
          <div class="stage-note full">关键点：问题与切片使用完全相同的百炼 {{ embedModel }} 模型编码，才能在同一 {{ embedDim }} 维向量空间中计算余弦相似度。</div>
        </div>

        <!-- 5 相似度检索 -->
        <div v-if="step === 5" class="stage-grid stage-5-lab">
          <div class="stage-card retrieval-controls">
            <div class="param-group">
              <div class="param-label-row">
                <label>相似度阈值（Threshold）</label>
                <strong>{{ threshold.toFixed(2) }}</strong>
              </div>
              <input v-model.number="threshold" type="range" min="0.1" max="0.85" step="0.05" />
            </div>
            <div class="param-group">
              <div class="param-label-row">
                <label>最多召回条数（Top-K）</label>
                <strong>Top {{ topK }}</strong>
              </div>
              <input
                v-model.number="topK"
                type="range"
                min="1"
                :max="Math.max(1, Math.min(6, scoredChunks.length))"
                step="1"
              />
            </div>
            <div class="retrieval-stat">
              真实余弦相似度命中 <strong>{{ retrievedChunks.length }}</strong> 条 / 共 {{ scoredChunks.length }} 条切片
            </div>
          </div>

          <div v-if="embedLoading" class="empty-tip">正在计算真实余弦相似度…</div>
          <div v-else class="sim-list">
            <div
              v-for="(c, idx) in scoredChunks"
              :key="c.id"
              :class="['sim-row', { hit: c.sim >= threshold && idx < topK }]"
            >
              <span class="sim-id">{{ c.id }}</span>
              <div class="sim-center">
                <div class="sim-snippet">{{ c.text.slice(0, 42) }}{{ c.text.length > 42 ? '…' : '' }}</div>
                <span class="sim-bar-wrap">
                  <span class="sim-bar" :style="{ width: (c.sim * 100) + '%', backgroundColor: barColor(c.sim) }"></span>
                </span>
              </div>
              <span class="sim-value">{{ c.sim.toFixed(3) }}</span>
              <span v-if="c.sim >= threshold && idx < topK" class="sim-hit">命中</span>
              <span v-else class="sim-miss">{{ c.sim < threshold ? '低于阈值' : '超出 Top-K' }}</span>
            </div>
          </div>
        </div>

        <!-- 6 重排序与手动筛选 -->
        <div v-if="step === 6" class="stage-grid stage-6">
          <div class="rerank-col">
            <div class="rerank-title">召回候选（可手动勾选 / 调序）<span>{{ rerankedCandidates.length }} 条</span></div>
            <div v-if="!rerankedCandidates.length" class="empty-tip">
              没有达到阈值的候选切片，请返回第 5 步调低相似度阈值。
            </div>
            <div
              v-for="(c, idx) in rerankedCandidates"
              :key="c.id"
              :class="['rerank-item', { out: excludedIds.has(c.id), kept: !excludedIds.has(c.id) }]"
            >
              <label class="rerank-check">
                <input
                  type="checkbox"
                  :checked="!excludedIds.has(c.id)"
                  @change="toggleInclude(c.id)"
                />
                <strong>{{ c.id }}</strong>
              </label>
              <span class="rerank-text">{{ c.text.slice(0, 26) }}…</span>
              <span class="rerank-score">{{ c.sim.toFixed(3) }}</span>
              <div class="rerank-ops">
                <button class="mini-op" :disabled="idx === 0" @click="moveOrder(idx, -1)">↑</button>
                <button class="mini-op" :disabled="idx === rerankedCandidates.length - 1" @click="moveOrder(idx, 1)">↓</button>
              </div>
            </div>
          </div>

          <div class="rerank-mid">
            <div class="rerank-arrow">→</div>
            <div class="rerank-filter">精排 · 去噪 · 控制上下文长度</div>
          </div>

          <div class="rerank-col">
            <div class="rerank-title">
              最终上下文
              <span>{{ finalContextChunks.length }} 条 · 约 {{ totalContextChars }} 字</span>
            </div>
            <div v-if="!finalContextChunks.length" class="empty-tip">请至少勾选保留 1 条上下文切片，才能进入第 7 步生成回答。</div>
            <div v-for="(c, idx) in finalContextChunks" :key="c.id" class="rerank-item kept">
              <span>#{{ idx + 1 }} {{ c.id }}</span>
              <span class="rerank-text">{{ c.text.slice(0, 28) }}…</span>
              <span class="kept-tag">{{ c.sim.toFixed(3) }}</span>
            </div>
          </div>
        </div>

        <!-- 7 真实生成答案 -->
        <div v-if="step === 7" class="stage-grid stage-7">
          <div class="stage-card">
            <div class="stage-card-head">
              <span class="stage-card-title">实时组装的 Prompt（所见即所发）</span>
              <div class="seg-btns mini">
                <button :class="{ active: answerStyle === 'strict' }" @click="applyStylePreset('strict')">详细溯源预设</button>
                <button :class="{ active: answerStyle === 'brief' }" @click="applyStylePreset('brief')">精简摘要预设</button>
              </div>
            </div>
            <div class="prompt-box">
              <div class="prompt-part">
                <span class="prompt-tag">系统指令（可自由编辑，将原样作为 System Message 发送）</span>
                <textarea v-model="systemPrompt" class="prompt-editor" rows="3"></textarea>
                <div class="prompt-live-mirror">{{ systemPrompt.trim() || '（空系统指令）' }}</div>
              </div>
              <div class="prompt-part">
                <span class="prompt-tag">选中的原文上下文（{{ finalContextChunks.length }} 条）</span>
                <p
                  v-for="c in finalContextChunks"
                  :key="c.id"
                  :class="['prompt-chunk', { highlight: highlightedCite === c.id }]"
                >
                  <strong>[{{ c.id }}]</strong> {{ c.text }}
                </p>
                <p v-if="!finalContextChunks.length" class="empty-inline">当前未选中任何原文切片。</p>
              </div>
              <div class="prompt-part">
                <span class="prompt-tag">用户问题</span>
                <p>{{ question || '（未输入问题）' }}</p>
              </div>
            </div>
          </div>

          <div class="stage-card answer-card">
            <div class="stage-card-head">
              <span class="stage-card-title">百炼 {{ genModel }} 真实生成输出</span>
              <button class="text-link" :disabled="genLoading || !finalContextChunks.length" @click="runRealGenerate(true)">
                {{ genLoading ? '生成中…' : '重新生成' }}
              </button>
            </div>
            <div v-if="!finalContextChunks.length" class="empty-tip">
              上下文为空，模型拒绝凭空编造。请返回第 5 或第 6 步勾选保留至少一条原文切片。
            </div>
            <div v-else-if="genLoading" class="empty-tip">
              正在调用阿里云百炼 {{ genModel }} 依据左侧完整 Prompt 生成回答…
            </div>
            <div v-else-if="genError" class="empty-tip">{{ genError }}</div>
            <div
              v-else
              class="answer-list"
              @mouseover="onAnswerInteraction($event, 'enter')"
              @mouseout="onAnswerInteraction($event, 'leave')"
              @click="onAnswerInteraction($event, 'click')"
            >
              <p v-for="line in renderedAnswerLines" :key="line.idx" v-html="line.html"></p>
            </div>
            <div class="answer-foot">
              <span class="answer-ok">✓ 百炼 {{ genModel }} 实时生成</span>
              悬停或点击回答中的 [C-001] 引用标签，可在左侧 Prompt 中高亮对应的原文切片。
            </div>
            <button class="btn-primary mini" @click="$emit('go', 'chat', { question, book: activePreset.book || '全部' })">带着此问题去全书问答页</button>
          </div>
        </div>
      </div>

      <!-- 步骤拦截提示 -->
      <div v-if="stepBlockReason" class="step-guard-tip">
        {{ stepBlockReason }}
      </div>

      <!-- 控制条 -->
      <div class="flow-controls">
        <button class="ctrl-btn" :disabled="step === 1" @click="prev">← 上一步</button>
        <div class="ctrl-dots">
          <button
            v-for="s in steps"
            :key="s.n"
            :disabled="!isStepReachable(s.n)"
            :class="{ active: step === s.n }"
            @click="go(s.n)"
          ></button>
        </div>
        <button class="ctrl-btn ctrl-next" :disabled="!canGoNext" @click="next">
          下一步 →
        </button>
      </div>
    </div>
  </div>
</template>
