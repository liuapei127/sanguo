<script setup>
import { ref, onMounted } from 'vue'

defineEmits(['go'])

const stats = ref([
  { value: '—', unit: '回', label: '已索引回目' },
  { value: '—', unit: '片', label: 'Milvus 切片' },
  { value: '—', unit: '位', label: '识别登场人物' },
  { value: '—', unit: '', label: '语料体积' }
])

onMounted(async () => {
  try {
    const resp = await fetch('/api/stats')
    if (!resp.ok) return
    const s = await resp.json()
    const sizeParts = String(s.total_size || '0 KB').split(' ')
    stats.value = [
      { value: String(s.chapters || 0), unit: '回', label: '已索引回目' },
      { value: Number(s.chunks || 0).toLocaleString(), unit: '片', label: 'Milvus 切片' },
      { value: String(s.figures_count || 0), unit: '位', label: '全书识别人物' },
      { value: sizeParts[0] || '0', unit: sizeParts[1] || '', label: '语料体积' }
    ]
  } catch {
    // 保持占位
  }
})

const features = [
  {
    mark: '源',
    title: '原文可溯源',
    desc: '每个回答都附带 Milvus 检索出的原著片段与回目出处，点开就能核对，不靠凭空编造。'
  },
  {
    mark: '人',
    title: '按典籍与人物提问',
    desc: '支持限定《三国演义》《红楼梦》《水浒传》或《西游记》，锁定诸葛亮、武松、孙悟空等人物，结合字号别名精准召回。'
  },
  {
    mark: '回',
    title: '定位到回目',
    desc: '答案自动标注出自哪部典籍哪一回，方便你翻原著对照，适合边读边问。'
  },
  {
    mark: '流',
    title: '流式回答',
    desc: '阿里云百炼 Qwen 逐字流式输出，Milvus + BM25 混合检索过程透明可见。'
  }
]

const hotQuestions = [
  '诸葛亮为什么要六出祁山？',
  '林黛玉为什么要在芒种节葬花？',
  '赤壁之战曹操为何败走华容道？',
  '贾雨村为什么看了护官符就乱判葫芦案？',
  '武松是怎样在景阳冈打虎的？',
  '孙悟空为什么被压在五行山下？'
]

const steps = [
  { n: '01', title: '切分入库', desc: '将四大名著按回目与段落切分，通过百炼向量模型写入 Milvus。' },
  { n: '02', title: '混合检索', desc: '用大白话提问，系统并行执行 Milvus 向量检索与 BM25 关键词召回。' },
  { n: '03', title: '溯源生成', desc: '百炼 Qwen 严格依据召回原文流式作答，右侧同步展示原文出处。' }
]
</script>

<template>
  <div class="home">
    <!-- Hero -->
    <section class="hero">
      <div class="hero-inner">
        <div class="hero-copy">
          <div class="hero-tag"><span></span> 专为四大名著打造的问答助手</div>
          <h1>问典籍，<em>有据可依</em></h1>
          <p class="hero-sub">
            不用翻完整部原著，直接问你想知道的。<br />
            每个答案都从原著中检索而来，附原文、标出处，读完就能去核对。
          </p>
          <div class="hero-actions">
            <button class="btn-primary" @click="$emit('go', 'chat')">
              开始提问
              <svg viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6" /></svg>
            </button>
            <button class="btn-ghost" @click="$emit('go', 'library')">看看知识库</button>
          </div>
          <div class="hero-note">Milvus 向量库 · 阿里云百炼驱动 · 原文实时溯源</div>
        </div>

        <div class="hero-visual">
          <div class="visual-paper">
            <div class="visual-head">
              <span class="visual-seal">典</span>
              <div><strong>名著智库</strong><small>四大名著智能问答</small></div>
            </div>
            <div class="visual-q">问：诸葛亮为什么要北伐？</div>
            <div class="visual-line"></div>
            <div class="visual-a">
              诸葛亮坚持北伐，主要有三层原因：<br /><br />
              <b>一、兑现对先帝的承诺</b><br />
              此臣所以报先帝而忠陛下之职分也<span class="visual-cite">[1]</span><br /><br />
              <b>二、以攻代守</b><br />
              主动北伐才能掌握战略主动<span class="visual-cite">[2]</span>
            </div>
            <div class="visual-src">
              <span class="visual-src-tag">原文出处</span>
              第九十一回 · 祭泸水汉相班师 伐中原武侯上表
            </div>
          </div>
          <div class="visual-badge">原文可核对</div>
        </div>
      </div>
    </section>

    <!-- 数据 -->
    <section class="stats-wrap">
      <div class="stats">
        <div v-for="s in stats" :key="s.label" class="stat">
          <div class="stat-value">{{ s.value }}<span>{{ s.unit }}</span></div>
          <div class="stat-label">{{ s.label }}</div>
        </div>
      </div>
    </section>

    <!-- 能力 -->
    <section class="section">
      <div class="section-head">
        <div>
          <div class="eyebrow">WHY 名著智库</div>
          <h2>不只是会聊天，更懂原著</h2>
        </div>
        <p>围绕「读原著」这件事设计的四个细节，让答案既好用又可验证。</p>
      </div>
      <div class="feature-grid">
        <article v-for="f in features" :key="f.title" class="feature-card">
          <div class="feature-mark">{{ f.mark }}</div>
          <h3>{{ f.title }}</h3>
          <p>{{ f.desc }}</p>
        </article>
      </div>
    </section>

    <!-- 热门问题 -->
    <section class="section section--tint">
      <div class="section-head">
        <div>
          <div class="eyebrow">TRY IT OUT</div>
          <h2>试试这些问题</h2>
        </div>
        <p>点任意一条，直接进入问答页发起真实 RAG 检索。</p>
      </div>
      <div class="question-grid">
        <button
          v-for="(q, i) in hotQuestions"
          :key="i"
          class="question-card"
          @click="$emit('go', 'chat', { question: q })"
        >
          <span class="question-num">0{{ i + 1 }}</span>
          <span class="question-text">{{ q }}</span>
          <svg viewBox="0 0 24 24"><path d="M4 12h16M14 6l6 6-6 6" /></svg>
        </button>
      </div>
    </section>

    <!-- 流程 -->
    <section class="section">
      <div class="section-head">
        <div>
          <div class="eyebrow">HOW IT WORKS</div>
          <h2>三步，把原著变成答案</h2>
        </div>
        <p>背后是 RAG（检索增强生成）的思路：先找原文，再组织语言。</p>
      </div>
      <div class="step-grid">
        <div v-for="s in steps" :key="s.n" class="step">
          <div class="step-n">{{ s.n }}</div>
          <h3>{{ s.title }}</h3>
          <p>{{ s.desc }}</p>
        </div>
      </div>
      <div class="center-cta">
        <button class="btn-primary" @click="$emit('go', 'chat')">进入智能问答</button>
      </div>
    </section>
  </div>
</template>
