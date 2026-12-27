/**
 * 3D 画面跑得慢时降低分辨率（集成显卡、旧手机、虚拟机），首屏和跑道共用。
 *
 * 每 15 帧算一次平均一帧用了多久，太久就按比例降，一两次就降到跑得动。显卡忙不过来时，页面常常是连着几帧很快、再卡
 * 一大下，所以看平均；其中最慢的一帧不算，偶尔卡一下没关系。降到底还是没有变快，多半不是画不动（比如省电模式把页面
 * 锁在每秒 30 帧），就还原，不白白变糊；还原以后更慢，再降回去。
 */
const WINDOW = 15
/** 平均一帧超过多少秒算慢，降的时候往多少秒靠。 */
const SLOW = 0.022
const GOAL = 0.017
/** 最低每个 CSS 像素画 0.75 个。 */
const FLOOR = 0.75

export function createQuality() {
  let quality = 1
  let count = 0
  let total = 0
  let worst = 0
  /** 刚开始在编译着色器、页面也还在准备，第一轮不算。 */
  let warm = false
  /** 第一次发现慢时平均一帧要多久；降到底以后要多久（正在试着还原时才有）。 */
  let first = 0
  let lowest = 0
  let settled = false
  return {
    /** 画布按几倍画；ratio 是最清楚时的倍数。 */
    scale: (ratio: number) => Math.max(Math.min(FLOOR, ratio), ratio * quality),
    /** 每画一张报一次：离上一张多久（秒）。 */
    frame(took: number, ratio: number) {
      if (settled) return
      count += 1
      total += took
      worst = Math.max(worst, took)
      if (count < WINDOW) return
      const mean = (total - worst) / (WINDOW - 1)
      count = total = worst = 0
      if (!warm || mean < SLOW) {
        warm = true
        return
      }
      if (lowest) {
        if (mean > lowest * 1.15) quality = FLOOR / ratio
        settled = true
        return
      }
      if (ratio * quality <= FLOOR) {
        if (mean > first * 0.92) {
          quality = 1
          lowest = mean
        } else settled = true
        return
      }
      first ||= mean
      quality = Math.max(FLOOR / ratio, quality * Math.min(0.9, Math.max(0.55, Math.sqrt(GOAL / mean))))
    },
  }
}
