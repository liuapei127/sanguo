<script setup>
import { ref, computed, onMounted } from 'vue'

defineEmits(['go'])
const docList = ref([])
const configList = ref([])
const totalSize = ref('—')
const activeDoc = ref('')
const fileInput = ref(null)
const uploadNotice = ref('')
const uploading = ref(false)
const loading = ref(true)
const backendOnline = ref(false)
const adminInput = ref('')
const adminToken = ref('')
const adminNotice = ref('')
const verifyingAdmin = ref(false)
const secureAdminConnection = window.isSecureContext

const pipelineSteps = [
  { n: 1, title: '上传文档', desc: '接收 .txt / .md 原文文件', state: 'done' },
  { n: 2, title: '文本切分', desc: '按回目与段落滑窗切分并提取人物', state: 'done' },
  { n: 3, title: '向量化入库', desc: '百炼 text-embedding-v3 写入 Milvus', state: 'done' },
  { n: 4, title: '混合检索', desc: 'Milvus 向量 + BM25 实时召回', state: 'running' }
]

const typeLabel = { txt: 'TXT', pdf: 'PDF', xlsx: 'XLSX', md: 'MD' }

const indexedCount = computed(() => docList.value.filter((d) => d.status === '已索引').length)
const totalChunks = computed(() => docList.value.reduce((sum, d) => sum + (d.chunks || 0), 0))

function applyLibraryData(data) {
  if (!data) return
  if (Array.isArray(data.documents)) {
    docList.value = data.documents
    if (docList.value.length && !docList.value.some((d) => d.id === activeDoc.value)) {
      activeDoc.value = docList.value[0].id
    }
  }
  if (Array.isArray(data.config)) {
    configList.value = data.config
  }
  if (data.summary?.total_size) {
    totalSize.value = data.summary.total_size
  }
  backendOnline.value = true
}

async function fetchLibrary() {
  loading.value = true
  try {
    const resp = await fetch('/api/library')
    if (!resp.ok) throw new Error('HTTP ' + resp.status)
    const data = await resp.json()
    applyLibraryData(data)
  } catch {
    backendOnline.value = false
  } finally {
    loading.value = false
  }
}

onMounted(fetchLibrary)

async function verifyAdmin() {
  if (!secureAdminConnection || verifyingAdmin.value) return
  const token = adminInput.value.trim()
  if (!token) return
  verifyingAdmin.value = true
  adminNotice.value = ''
  try {
    const resp = await fetch('/api/admin/session', {
      headers: { Authorization: `Bearer ${token}` },
      cache: 'no-store'
    })
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok || data.admin !== true) throw new Error(data.detail || '管理员验证失败')
    adminToken.value = token
    adminInput.value = ''
    adminNotice.value = '管理员已验证，可以上传文档。刷新或离开本页面后需要重新验证。'
  } catch (err) {
    adminToken.value = ''
    adminNotice.value = err.message
  } finally {
    verifyingAdmin.value = false
  }
}

function clearAdmin() {
  adminToken.value = ''
  adminInput.value = ''
  adminNotice.value = ''
}

function triggerUpload() {
  if (uploading.value || !adminToken.value || !secureAdminConnection) return
  fileInput.value?.click()
}

async function handleFileChange(e) {
  const file = e.target.files?.[0]
  e.target.value = ''
  if (!file || !adminToken.value || !secureAdminConnection) return

  uploading.value = true
  uploadNotice.value = `正在上传并索引「${file.name}」，请稍候…`

  try {
    const formData = new FormData()
    formData.append('file', file)
    const resp = await fetch('/api/library/upload', {
      method: 'POST',
      headers: { Authorization: `Bearer ${adminToken.value}` },
      body: formData
    })
    const data = await resp.json().catch(() => ({}))
    if (!resp.ok) {
      if (resp.status === 401 || resp.status === 503) clearAdmin()
      throw new Error(data.detail || `上传失败 (${resp.status})`)
    }
    if (data.library) {
      applyLibraryData(data.library)
    }
    if (data.document?.id) {
      activeDoc.value = data.document.id
    }
    uploadNotice.value = `「${file.name}」已完成切分并写入 Milvus（共 ${data.document?.chunks ?? 0} 个切片）`
  } catch (err) {
    uploadNotice.value = `上传失败：${err.message}`
  } finally {
    uploading.value = false
  }
}
</script>

<template>
  <div class="page">
    <div class="page-wrap">
      <div class="page-head">
        <div>
          <div class="eyebrow">KNOWLEDGE BASE</div>
          <h1>知识库</h1>
          <p>这里管理问答所依据的原始资料。文档切分后通过百炼向量模型实时写入 Milvus 向量库。</p>
        </div>
        <button class="btn-primary" @click="$emit('go', 'chat')">去提问</button>
      </div>

      <!-- 概览 -->
      <div class="kb-overview">
        <div><strong>{{ docList.length }}</strong><span>全部文档</span></div>
        <div><strong>{{ indexedCount }}</strong><span>已索引</span></div>
        <div><strong>{{ totalChunks.toLocaleString() }}</strong><span>文本切片</span></div>
        <div><strong>{{ totalSize }}</strong><span>语料体积</span></div>
      </div>

      <!-- 文档列表 -->
      <section class="panel">
        <div class="panel-head">
          <h2>文档列表</h2>
          <button class="btn-outline" :disabled="uploading || !adminToken" @click="triggerUpload">
            {{ uploading ? '索引中…' : '+ 上传文档 (.txt / .md)' }}
          </button>
          <input
            ref="fileInput"
            type="file"
            accept=".txt,.md"
            class="sr-only"
            @change="handleFileChange"
          />
        </div>
        <div class="admin-upload">
          <template v-if="adminToken">
            <span>管理员上传权限已开启</span>
            <button class="btn-outline" :disabled="uploading" @click="clearAdmin">退出管理员</button>
          </template>
          <template v-else>
            <span>文档上传仅限管理员，访客可以浏览和提问。</span>
            <form v-if="secureAdminConnection" class="admin-upload-form" @submit.prevent="verifyAdmin">
              <label class="sr-only" for="admin-upload-token">管理员密钥</label>
              <input id="admin-upload-token" v-model="adminInput" type="password" autocomplete="off" placeholder="管理员密钥" :disabled="verifyingAdmin" />
              <button class="btn-outline" type="submit" :disabled="verifyingAdmin || !adminInput.trim()">{{ verifyingAdmin ? '验证中…' : '验证管理员' }}</button>
            </form>
            <small v-else>管理员上传需要通过 HTTPS 或本机安全连接访问。</small>
          </template>
          <p v-if="adminNotice" role="status">{{ adminNotice }}</p>
        </div>
        <div v-if="uploadNotice" class="upload-notice">{{ uploadNotice }}</div>
        <div v-if="loading" class="empty-tip">正在从后端加载知识库数据…</div>
        <div v-else-if="!docList.length" class="empty-tip">知识库暂无文档，请先运行索引脚本或上传文档。</div>
        <div v-else class="doc-list">
          <button
            v-for="d in docList"
            :key="d.id"
            :class="['doc-row', { active: activeDoc === d.id }]"
            @click="activeDoc = d.id"
          >
            <span :class="['doc-icon', 'doc-icon--' + d.type]">{{ typeLabel[d.type] || 'FILE' }}</span>
            <span class="doc-main">
              <strong>{{ d.name }}</strong>
              <small>{{ d.size }} · {{ d.chapters ? d.chapters + ' 回' : '通用文档' }} · {{ d.chunks ? d.chunks.toLocaleString() + ' 个切片' : '未切分' }}</small>
            </span>
            <span :class="['doc-status', { ok: d.status === '已索引' }]">{{ d.status }}</span>
            <span class="doc-time">{{ d.updated }}</span>
          </button>
        </div>
      </section>

      <!-- 处理流程 -->
      <section class="panel">
        <div class="panel-head"><h2>处理流程</h2><span class="panel-hint">文档变成可检索知识的四个步骤</span></div>
        <div class="pipeline">
          <div v-for="(s, i) in pipelineSteps" :key="s.n" class="pipe-step">
            <div :class="['pipe-dot', s.state]">{{ s.state === 'done' ? '✓' : s.n }}</div>
            <strong>{{ s.title }}</strong>
            <small>{{ s.desc }}</small>
            <span v-if="i < pipelineSteps.length - 1" class="pipe-line"></span>
          </div>
        </div>
      </section>

      <!-- 配置 -->
      <section class="panel">
        <div class="panel-head">
          <h2>检索配置</h2>
          <span class="panel-hint">{{ backendOnline ? '实时后端参数' : '后端未连接' }}</span>
        </div>
        <div class="config-grid">
          <div v-for="c in configList" :key="c.label" class="config-item">
            <span>{{ c.label }}</span>
            <strong>{{ c.value }}</strong>
          </div>
        </div>
      </section>

      <div class="tip-bar">
        <span class="tip-mark">状态</span>
        {{ backendOnline ? '已连接 Milvus 向量数据库与阿里云百炼服务，新上传的 .txt / .md 文档将实时切分入库并参与检索。' : '当前未检测到后端 API，请启动 FastAPI 服务（127.0.0.1:8000）。' }}
      </div>
    </div>
  </div>
</template>
