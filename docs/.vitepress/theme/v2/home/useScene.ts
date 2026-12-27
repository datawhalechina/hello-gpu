/**
 * 首页会动的画面（HeroSea、ZoneIsland、HomeAtlas 等）和页面之间共用的几件事：快要看见时才开始下载和初始化，滚出屏幕就停，
 * 减弱动效时停住，切换亮暗时重新读颜色。组件卸载时全部收干净。
 */
import { onBeforeUnmount, onMounted, type Ref } from 'vue'

export interface SceneHooks {
  /** 第一次快要进入视口：这时才下载画面的代码、开 WebGL。 */
  start(): void
  visible(on: boolean): void
  /** 系统或站点设置了减弱动效（简洁模式也算）。 */
  still(on: boolean): void
  /** 亮暗换了，颜色要重新读。 */
  relook(): void
}

/** ahead 是离视口还有多远就开始下载。 */
export function useScene(root: Ref<HTMLElement | null>, hooks: SceneHooks, ahead = '400px') {
  const stop: (() => void)[] = []

  onMounted(() => {
    const el = root.value
    if (!el || typeof IntersectionObserver === 'undefined') return

    const media = matchMedia('(prefers-reduced-motion: reduce)')
    const shell = el.closest('.hg-shell')
    const readStill = () => hooks.still(media.matches || shell?.getAttribute('data-hg-motion') === 'reduce')
    readStill()
    media.addEventListener('change', readStill)
    const motion = new MutationObserver(readStill)
    if (shell) motion.observe(shell, { attributes: true, attributeFilter: ['data-hg-motion'] })

    const theme = new MutationObserver(() => hooks.relook())
    theme.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })

    const near = new IntersectionObserver((entries) => {
      if (!entries.some((e) => e.isIntersecting)) return
      near.disconnect()
      hooks.start()
    }, { rootMargin: ahead })
    near.observe(el)
    const seen = new IntersectionObserver((entries) => hooks.visible(entries[entries.length - 1].isIntersecting))
    seen.observe(el)

    stop.push(() => {
      media.removeEventListener('change', readStill)
      motion.disconnect()
      theme.disconnect()
      near.disconnect()
      seen.disconnect()
    })
  })

  onBeforeUnmount(() => stop.forEach((f) => f()))
}
