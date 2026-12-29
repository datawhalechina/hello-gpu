import DefaultTheme from 'vitepress/theme'
import 'katex/dist/katex.min.css'
import './custom.css'
import './math.css'
import './v2/tokens.css'
import { inBrowser, useData, withBase, type Router, type Theme } from 'vitepress'
import { defineAsyncComponent, h, type Component } from 'vue'
import SidebarToggle from './SidebarToggle.vue'
import UiIcon from './UiIcon.vue'
import HgLayout from './v2/HgLayout.vue'
import StageLayout from './v2/StageLayout.vue'
import DungeonLayout from './v2/DungeonLayout.vue'
import CompanionHost from './v2/companion/host.ts'
import { registerKit } from '../../components/kit/index.ts'
import { loadTex, prepareTex } from '../../components/kit/tex.ts'

// 新版布局（09 第 1 节）：frontmatter `layout: hg`（通用页面）、`layout: stage`（关卡）、`layout: dungeon`（副本，X-01）。
// 这些页面不经过默认主题的导航和侧边栏，旧版页面照旧使用默认主题。
const v2Layouts: Record<string, Component> = { hg: HgLayout, stage: StageLayout, dungeon: DungeonLayout }

// 只有旧版章节页用的组件（连同它们读的旧版目录 outline.mjs）：单独成块，旧版页面用到时才加载，
// 不进新版页面的首屏 JS（09 第 6 节）。服务端照常渲染，脚本下载完就接管。
const MermaidDiagram = defineAsyncComponent(() => import('./MermaidDiagram.vue'))
const ImplementationTabs = defineAsyncComponent(() => import('../../components/ImplementationTabs.vue'))
const ChapterMeta = defineAsyncComponent(() => import('./ChapterMeta.vue'))
const ChapterPrelude = defineAsyncComponent(() => import('./ChapterPrelude.vue'))
const NewStagesNotice = defineAsyncComponent(() => import('./NewStagesNotice.vue'))

// 旧版页面顶部的公告条（M-02 上线切换）：告诉老读者新版已上线、旧版地址不变。
const Announcement = () => h('div', {
  class: 'announcement-banner',
}, [h('span', { class: 'announcement-label' }, '新版上线'), h('span', null, '闯关式新版教程已上线（新手村开放），旧版章节地址不变。'), h('a', { href: withBase('/') }, '进入新版 ↗'), h('a', { href: 'https://github.com/datawhalechina/hello-gpu/issues' }, '反馈问题 ↗')])

// 站内换页时，VitePress 先换上新页面，再用 window.scrollTo 回到顶部（后退时恢复原来的位置，带 # 时跳到那一节）。
// html 上的 scroll-behavior: smooth 本来是给页内锚点用的，却把这一下也变成了从旧位置往上滑：
// 读者看到新页面先停在半中间，再慢慢滑到顶上，像是在原页面里先跳了一下。
// 所以换页时临时改成瞬间滚动，两帧以后（VitePress 的滚动已经做完）再恢复。同一页里的锚点跳转不经过这里，照旧平滑。
function instantScrollOnPageChange(router: Router) {
  const html = document.documentElement
  const previous = router.onAfterPageLoad
  router.onAfterPageLoad = async (to) => {
    await previous?.(to)
    html.style.scrollBehavior = 'auto'
    requestAnimationFrame(() => requestAnimationFrame(() => html.style.removeProperty('scroll-behavior')))
  }
}

export default {
  extends: DefaultTheme,
  async enhanceApp({ app, router }) {
    app.component('MermaidDiagram', MermaidDiagram)
    app.component('ImplementationTabs', ImplementationTabs)
    app.component('ChapterMeta', ChapterMeta)
    registerKit(app)
    // 组件里的公式：构建时先备好 KaTeX，页面发出去时公式已经画好；浏览器里空下来才下载，画新的公式用
    if (import.meta.env.SSR) await loadTex()
    if (inBrowser) {
      instantScrollOnPageChange(router)
      prepareTex()
    }
  },
  Layout() {
    const { frontmatter } = useData()
    const v2 = v2Layouts[frontmatter.value.layout]
    // 新版页面旁边坐着陪学的小核；放在布局外面，换一种布局时它不重建，聊天还在。
    if (v2) return [h(v2), h(CompanionHost)]
    return h(DefaultTheme.Layout, null, {
      'layout-top': () => [h(Announcement), h(SidebarToggle)],
      'nav-bar-title-after': () => h('span', { class: 'hg-nav-tagline' }, '从理解到优化'),
      'sidebar-nav-before': () => h('div', { class: 'hg-sidebar-label' }, '全书目录'),
      'sidebar-nav-after': () => h('div', { class: 'hg-sidebar-colophon' }, [
        h('div', { class: 'hg-sidebar-brand' }, [
          h(UiIcon, { name: 'chip', size: 22 }),
          h('strong', null, 'Hello GPU'),
        ]),
        h('span', null, '看懂 GPU，亲手优化每一次计算。'),
      ]),
      // 章节位置条下面是「新版对应关卡」的提示（M-01，新版上线以后才出现）。
      'doc-before': () => [h(ChapterPrelude), h(NewStagesNotice)],
    })
  }
} satisfies Theme
