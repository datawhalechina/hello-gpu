import { defineAsyncComponent, hydrateOnVisible, type AsyncComponentLoader, type Component } from 'vue'

/**
 * 按需加载、滚到附近才接管的组件（09 第 6 节的首屏 JS 预算，构建后由 scripts/check-js-budget.mjs 检查）。
 *
 * 组件的代码单独成块，不在页面 HTML 的首屏 JS 里；服务端照常渲染，页面先显示服务端渲染好的 HTML，
 * 脚本在后台下载，组件进入视口前 600px 才接管（hydrate）点击和键盘。站内跳转到新页面时，下载完就直接渲染。
 *
 * 接管比页面晚：这时存档、挑战的草稿和记录可能已经读好了。所以这样加载的组件（连同它里面的组件）挂载之前
 * 只能按 props 和自己的状态渲染，偏好、存档、草稿这些等 onMounted 以后再用（Sandbox 的 mounted、HintLadder 的空记录），
 * 否则接管时和服务端渲染的 HTML 对不上。
 *
 * 用法：关卡页 <script setup> 里 const Board = lazy(() => import('./scenes/Board.vue'))；场景里要按需加载 kit 的大组件，
 * 从这里 import（import { Sandbox } from '@kit/lazy.ts'），不要 import '@kit/Sandbox.vue'（那样会跟着页面一起进首屏）。
 */
export function lazy<T extends Component>(loader: AsyncComponentLoader<T>): T {
  return defineAsyncComponent({ loader, hydrate: hydrateOnVisible({ rootMargin: '600px' }) })
}

// kit 里的大组件：模拟器可视化、代码沙盒、讲解动画、Agent 控制台。kit/index.ts 全局注册的就是这几个，Markdown 里直接写。
export const ScenePlayer = lazy(() => import('../animation/ScenePlayer.vue'))
export const ThreadBot = lazy(() => import('./ThreadBot.vue'))
export const Sandbox = lazy(() => import('./Sandbox.vue'))
export const RobotGrid = lazy(() => import('./RobotGrid.vue'))
export const WaveView = lazy(() => import('./WaveView.vue'))
export const MemoryView = lazy(() => import('./MemoryView.vue'))
export const AgentConsole = lazy(() => import('./AgentConsole.vue'))
