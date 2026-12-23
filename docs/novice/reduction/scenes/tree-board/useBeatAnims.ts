/**
 * 货架板每一拍的小动画计时：
 * - usePaceAnims：同步闸门「快队先到干等 → 慢线程追赶 → 双扇闸门拉开」和工作拍「快小队先算完、慢小队稍后」的进度；
 * - useOutTicks：原子加「一个一个排队进闸」的回放。
 * 减弱动效（reduced() 为真）时都直接跳到结束。计时器由调用方在换拍、卸载时用 stop() 停掉。
 */
import { ref } from 'vue'
import type { OutTickItem } from '../../stepDetail.ts'

export function usePaceAnims(opts: { reduced: () => boolean; multiWave: () => boolean }) {
  /** 同步闸门动画进度（0..1） */
  const syncProg = ref(1)
  /** 工作拍快慢进度（0..1） */
  const workProg = ref(1)
  let syncRaf: number | null = null
  let workRaf: number | null = null

  function stop() {
    if (syncRaf !== null) cancelAnimationFrame(syncRaf)
    syncRaf = null
    if (workRaf !== null) cancelAnimationFrame(workRaf)
    workRaf = null
  }

  /** 播放「先做完的线程在闸门前干等 -> 慢的线程追赶撞线 -> 双扇闸门向两侧拉开」动画 */
  function replaySyncWait() {
    if (syncRaf !== null) cancelAnimationFrame(syncRaf)
    syncRaf = null
    if (opts.reduced() || !opts.multiWave()) {
      syncProg.value = 1
      return
    }
    const duration = 1480
    const start = performance.now()
    syncProg.value = 0.02
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      syncProg.value = p
      if (p < 1) syncRaf = requestAnimationFrame(tick)
      else syncRaf = null
    }
    syncRaf = requestAnimationFrame(tick)
  }

  /** 播放工作拍「小队 0 较快完成、小队 1 稍慢完成」进度差，铺垫为什么下一行需要同步等人 */
  function triggerWorkPace() {
    if (workRaf !== null) cancelAnimationFrame(workRaf)
    workRaf = null
    if (opts.reduced() || !opts.multiWave()) {
      workProg.value = 1
      return
    }
    const duration = 760
    const start = performance.now()
    workProg.value = 0.08
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration)
      workProg.value = p
      if (p < 1) workRaf = requestAnimationFrame(tick)
      else workRaf = null
    }
    workRaf = requestAnimationFrame(tick)
  }

  return { syncProg, workProg, replaySyncWait, triggerWorkPace, stop }
}

function intervalFor(total: number): number {
  if (total <= 4) return 680
  if (total <= 32) return 95
  return 42
}

/** ticks() 返回这一拍往 out[0] 写的逐线程序列；cursor 是已经加到第几个（1..ticks.length）。 */
export function useOutTicks(opts: { ticks: () => readonly OutTickItem[]; reduced: () => boolean }) {
  const cursor = ref(0)
  const playing = ref(false)
  let timer: ReturnType<typeof setTimeout> | null = null

  function stop() {
    if (timer !== null) clearTimeout(timer)
    timer = null
    playing.value = false
  }

  function scheduleNext() {
    if (!playing.value) return
    const ticks = opts.ticks()
    if (!ticks.length || cursor.value >= ticks.length) {
      stop()
      return
    }
    timer = setTimeout(() => {
      const list = opts.ticks()
      if (!playing.value || !list.length) {
        stop()
        return
      }
      if (cursor.value < list.length) {
        cursor.value++
        if (cursor.value < list.length) scheduleNext()
        else stop()
      } else {
        stop()
      }
    }, intervalFor(ticks.length))
  }

  /** 从第 1 个人重新排；普通加、只有一个人、减弱动效时直接排完 */
  function replay() {
    stop()
    const ticks = opts.ticks()
    if (!ticks.length) {
      cursor.value = 0
      return
    }
    if (opts.reduced() || ticks[0].op !== 'atomic' || ticks.length === 1) {
      cursor.value = ticks.length
      return
    }
    cursor.value = 1
    playing.value = true
    scheduleNext()
  }

  function toggle() {
    const ticks = opts.ticks()
    if (!ticks.length) return
    if (playing.value) {
      stop()
      return
    }
    if (cursor.value >= ticks.length) cursor.value = 1
    playing.value = true
    scheduleNext()
  }

  function stepOnce() {
    stop()
    const ticks = opts.ticks()
    if (!ticks.length) return
    if (cursor.value >= ticks.length) cursor.value = 1
    else cursor.value++
  }

  function finishNow() {
    stop()
    cursor.value = opts.ticks().length
  }

  return { cursor, playing, replay, toggle, stepOnce, finishNow, stop }
}
