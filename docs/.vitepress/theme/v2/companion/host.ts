/**
 * 陪学的小核挂在布局旁边（theme/index.ts），不在布局里面：换页时聊天还在。
 * 页面打开、空下来以后才下载，不占首屏；调大模型的那部分（120～180 KB，看协议）要等读者接上 Key、打开小窗才下载。
 */
import { defineComponent, h, onMounted, shallowRef, type Component } from 'vue'

export default defineComponent({
  name: 'CompanionHost',
  setup() {
    const view = shallowRef<Component | null>(null)
    const load = () => import('./Companion.vue').then((m) => { view.value = m.default }, () => { /* 没下载成就没有小核，页面照常 */ })
    const idle = () => ('requestIdleCallback' in window ? requestIdleCallback(load, { timeout: 4000 }) : setTimeout(load, 1500))
    onMounted(() => {
      if (document.readyState === 'complete') idle()
      else addEventListener('load', idle, { once: true })
    })
    return () => (view.value ? h(view.value) : null)
  },
})
