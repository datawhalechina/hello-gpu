/**
 * 首页「真卡上跑出来的数字」那一节的构建时数据（VitePress 的数据加载器，同 labArchive.data.ts）。
 *
 * 读实验档案馆里 3-9 Attention、Triton 路线最近一次真机记录，页面上的耗时都从这里来，不手写。
 * 以后补了新的记录，首页跟着换；一条都没有时是 null，这一节整个不出现。
 */
import { checkArchive, loadArchive } from '../../scripts/course/lab-data-check.mjs'
import { latestTimings, type RecordTimings } from './labArchive.ts'

declare const data: RecordTimings | null
export { data }

export default {
  watch: ['../lab/data/trial-attention/*.json'],
  load: (): RecordTimings | null => latestTimings(checkArchive(loadArchive()).entries, 'trial-attention', 'triton'),
}
