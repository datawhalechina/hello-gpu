/**
 * 电脑上怎么填空：pick 从选项里选（默认，和手机一样），type 自己写（加载编辑器）。
 * 代码沙盒（Sandbox）和 1-14 的 AgentCode 共用一份：在一处换了，这次打开的页面上别的沙盒跟着换；不存进存档。
 * 手机宽度一律从选项里选（03 第 7 节），不看这个值。
 */
import { ref } from 'vue'

export type FillBy = 'pick' | 'type'

export const fillBy = ref<FillBy>('pick')
