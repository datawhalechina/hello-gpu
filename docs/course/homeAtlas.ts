/** 首页「GPU 图谱」用到的硬件参数：从 hardware.json 里挑出来，不手写。构建时由 homeAtlas.data.ts 读一次。 */
import { DEFAULT_DEVICE_ID, deviceById, formatParam } from './hardware.ts'

/** 要用的参数，写法是「数字 单位」，例如「640 GB/s」。 */
const KEYS = [
  'vramSize', 'vramType', 'memoryBandwidth', 'bus', 'shaderEngines', 'cuCount', 'cusPerWgp', 'simdsPerCu', 'lanesPerSimd',
  'streamProcessors', 'l2Cache', 'infinityCache', 'vgprPerSimd', 'ldsPerWgp', 'l0PerCu', 'scalarCache', 'instructionCache',
] as const

/** device 是卡的名字；wgps 和 simds 是整颗芯片、一个 WGP 里各有几个。 */
export type AtlasFacts = Record<(typeof KEYS)[number], string> & { device: string; wgps: number; simds: number }

export function atlasFacts(): AtlasFacts {
  const { name, params } = deviceById(DEFAULT_DEVICE_ID)!
  const count = (key: string) => Number(params[key].value)
  return {
    ...(Object.fromEntries(KEYS.map((key) => [key, formatParam(params[key])])) as Record<(typeof KEYS)[number], string>),
    device: name.replace('AMD Radeon ', ''),
    wgps: count('cuCount') / count('cusPerWgp'),
    simds: count('cusPerWgp') * count('simdsPerCu'),
  }
}
