<script setup>
import { ref, nextTick, onMounted, onUnmounted } from 'vue'
import SiteHeader from './components/SiteHeader.vue'
import SiteFooter from './components/SiteFooter.vue'
import HomeView from './views/HomeView.vue'
import ChatView from './views/ChatView.vue'
import RagFlowView from './views/RagFlowView.vue'
import LibraryView from './views/LibraryView.vue'
import FiguresView from './views/FiguresView.vue'

const viewMap = {
  home: HomeView,
  chat: ChatView,
  rag: RagFlowView,
  library: LibraryView,
  figures: FiguresView
}
const views = Object.keys(viewMap)
const currentView = ref('home')
const chatPayload = ref(null)
let payloadSeq = 0

function syncFromHash() {
  const h = window.location.hash.replace('#', '')
  if (views.includes(h)) {
    currentView.value = h
  } else if (!h) {
    currentView.value = 'home'
  }
}

onMounted(() => {
  syncFromHash()
  window.addEventListener('hashchange', syncFromHash)
})

onUnmounted(() => {
  window.removeEventListener('hashchange', syncFromHash)
})

async function go(view, payload = null) {
  if (!views.includes(view)) return
  if (view === 'chat' && payload) {
    chatPayload.value = { ...payload, seq: ++payloadSeq }
  }
  currentView.value = view
  const targetHash = '#' + view
  if (window.location.hash !== targetHash) {
    window.history.pushState(null, '', targetHash)
  }
  await nextTick()
  window.scrollTo({ top: 0, behavior: 'smooth' })
}
</script>

<template>
  <div class="site" :class="{ 'site--chat': currentView === 'chat' }">
    <SiteHeader :current="currentView" @navigate="go" />

    <div class="site-main">
      <KeepAlive :include="['ChatView']">
        <component
          :is="viewMap[currentView]"
          :pending-payload="currentView === 'chat' ? chatPayload : null"
          @go="go"
        />
      </KeepAlive>
    </div>

    <SiteFooter v-if="currentView !== 'chat'" @navigate="go" />
  </div>
</template>
