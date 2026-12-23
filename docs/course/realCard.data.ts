/** 真卡对照数据（构建时）。VitePress 的数据加载器：只把 realCard.ts 挑出的数序列化进页面，原始样本不进网页。 */
import { readFileSync } from 'node:fs'
import { buildRealCard, type RealCard } from './realCard.ts'

declare const data: RealCard
export { data }

export default {
  watch: ['./real-card.json'],
  load(): RealCard {
    return buildRealCard(JSON.parse(readFileSync(new URL('./real-card.json', import.meta.url), 'utf8')))
  },
}
