/**
 * 页面上的旋钮登记处：Knob 挂载时报到，卸载时注销。
 * 陪学的小核（theme/v2/companion/）靠它知道这一页有哪些旋钮、现在是多少，也靠它拨给读者看。
 */
import type { ComputedRef } from 'vue'

export type KnobValue = number | string | boolean

export interface KnobEntry {
  props: Readonly<{
    label: string
    code?: string
    modelValue: KnobValue
    min?: number
    max?: number
    step: number
    unit: string
    on: string
    off: string
    disabled: boolean
  }>
  mode: ComputedRef<'seg' | 'step' | 'switch'>
  items: ComputedRef<{ value: number | string; label?: string }[]>
  set(value: KnobValue): void
}

/** 键是旋钮最外层的元素。 */
export const knobs = new Map<Element, KnobEntry>()
