/**
 * 3-10 的数（构建时）。VitePress 的数据加载器（同 course/labArchive.data.ts、forge/behind-pytorch/traces.data.ts）：load() 在
 * 构建和开发服务器的 Node 里运行，结果序列化进本关的页面。
 *
 * 读 docs/lab/data/ 下的全部条目，用 scripts/course/lab-data-check.mjs 检查（和 npm run course:check 同一套规则）；再用
 * archive.ts 的 buildEvidence 挑出这一关要的几张表、自动调参的记录和台账。档案里缺了哪一样，构建就停下，报出是哪一条。
 */
import { checkArchive, loadArchive } from '../../../scripts/course/lab-data-check.mjs'
import { formatError } from '../../../scripts/course/stage-check.mjs'
import { buildEvidence } from './archive.ts'
import type { Evidence } from './method.ts'

declare const data: Evidence
export { data }

export default {
  // 相对这个文件：条目改了、加了、删了，或者格式说明改了，都要重新挑
  watch: ['../../lab/data/**/*.json', '../../lab/schema.json'],
  load(): Evidence {
    const { errors, entries } = checkArchive(loadArchive())
    if (errors.length) {
      throw new Error(`实验档案馆的条目没有通过检查（npm run course:check 也会列出来）：\n${errors.map(formatError).join('\n')}`)
    }
    return buildEvidence(entries)
  },
}
