/**
 * 2-6 路线进阶：三段探索和挑战里的数（纯函数，单测在 scripts/tests/forge-route-advanced.test.mjs）。
 * 解读的句子写在各个场景里，这里只算数，再放上「配置写错了」的几种情况。
 *
 * 三段探索和实验室 Notebook「动手」的三段一一对应：启动配置、每组多大、组数定死以后；挑战对应「补上循环」「组数只等于 CU 数」。
 * - 启动配置（LaunchCheck）：一次启动从编译到同步要过的五步，配置写错时在哪一步报出来。
 *   HIP：hello_gpu 启动前用 hipDeviceGetAttribute 查一组最多几个线程，超了就不启动；启动后马上调用 hipGetLastError
 *   （notebooks/common/src/hello_gpu/templates/binary_f32.hip 的 validate、launch）。kernel 跑起来以后的错，HIP 文档
 *   Error handling 的例子在 hipDeviceSynchronize 这一步查；读到没分配的地址这种错，ROCm 不等同步：在一块 R9700
 *   （同为 gfx1201，ROCm 10.0.0）上试过，启动照常返回，GPU 一出错，运行时就打印 Memory access fault 并结束整个进程（实验档案馆
 *   2-6 HIP 那条记录的 note）。同一个 stream 里的活按排队的顺序做，不同 stream 之间不保证先后
 *   （HIP 文档 Asynchronous concurrent execution）。
 *   Triton：num_warps 要是 2 的幂，选项不对，编译之前就报错（Triton 3.8.0 third_party/amd/backend/compiler.py 的
 *   HIPOptions.__post_init__）；BLOCK 是 tl.constexpr，tl.arange 的长度要是 2 的幂，编译时报错；constexpr 参数的值不同就
 *   各编一份（triton.jit 文档）。这两种报错的原文 R-02 在参考机器上对过。读到没分配的地址：Triton 3.8.0 默认把读写编成
 *   buffer 指令，同一块卡上偏移多加 2³⁶ 个元素也不出错，读到的还是原来那个位置的数；设 AMDGCN_USE_BUFFER_OPS=0 关掉
 *   buffer 指令以后，才和 HIP 版一样被结束（2-6 Triton 那条记录的 note）。
 * - 每组多大（WaveFill，派满组）：组数、每组线程、每组 wave、每个 CU 分到的 wave、每个线程算几个，算法同 hello_gpu lab.py 的
 *   _launch_shape，就是 hg.sweep 表里的这几列。
 *   一个 CU 同时住得下几组，用新手村模拟器的占用率规则（docs/sim/timing.ts 的 occupancy，参数是 docs/sim/params.ts 的
 *   示意值）：每条 SIMD 最多住 waveSlots（16）个 wave，一组的 wave 一起住进同一个 WGP，一个 WGP 最多住 32 组（只有一个
 *   wave 的组不算）。寄存器、LDS 按最少算，只看 wave 的名额。按 WGP 算出的组数平均分给它的两个 CU（hardware.json 的
 *   cusPerWgp）；哪一组住进哪个 CU 由硬件定。这套规则是 RDNA 2 起的样子（AMD GPUOpen 的 Occupancy explained；LLVM
 *   AMDGPU 后端的 getMaxWavesPerEU 从 gfx10.3 起也按每条 SIMD 16 个算）。参考机器（RX 9070 XT，gfx1201）上 rocminfo 报
 *   SIMDs per CU 2、Max Waves Per CU 32，合每条 SIMD 16 个（2-6 两条档案记录里 rocminfo 那个单元）。
 * - 组数定死以后（GridStride）：组数是 CU 数的 1、4、16、64 倍。一个线程只算一个时，没写到的元素 = n − 组数 × 每组管的元素，
 *   就是 hg.sweep 报的「有 k/n 个元素没写到」；补上循环以后全部写到，一个线程最多算 ⌈n ÷ 一轮⌉ 轮。
 * - 挑战（WaveFill，组数定死）：每个 CU 4 组（★2 比的 four）或 1 组（★3 比的 one），每组多大才住得满。
 */
import { DEFAULT_DEVICE_ID, HARDWARE_DEVICES } from '../../course/hardware.ts'
import type { DeviceRecord } from '../../course/progress.ts'
import { SIM_PARAMS } from '../../sim/params.ts'
import { occupancy } from '../../sim/timing.ts'
import { BOOK_WAVE, HIP_MAX_THREADS, TRITON_NUM_WARPS, waveOf } from '../first-real-kernel/kernel.ts'

export const STAGE_ID = 'forge-route-advanced'

export type Route = 'hip' | 'triton'

// ── 写法 ──────────────────────────────────────────────────────────────────

/** 1234567 → 1,234,567（不用 toLocaleString：服务端和浏览器的区域设置可能不同）。 */
export function grouped(value: number): string {
  return String(value).replace(/\B(?=(\d{3})+(?!\d))/g, ',')
}

/** 个数：整数照写并分组；不是整数的写 3 位有效数字（0.5、0.0039、10.7）。 */
export function countOf(value: number): string {
  if (Number.isInteger(value)) return grouped(value)
  return String(Number(value.toPrecision(3)))
}

/** part 占 whole 的多少：整除时写成 1/k，否则写百分数（3 位有效数字）。 */
export function shareText(part: number, whole: number): string {
  if (part <= 0) return '0'
  if (part >= whole) return '全部'
  if (whole % part === 0) return `1/${grouped(whole / part)}`
  return `${Number(((part / whole) * 100).toPrecision(3))}%`
}

// ── Notebook 里的数据和配置 ───────────────────────────────────────────────

/** Notebook 的数据：2²⁶ 个 FP32 元素，四个数组各 256 MiB。 */
export const N_EXPONENT = 26
export const N = 2 ** N_EXPONENT

/** 「每组多大」一段 hg.sweep 扫的配置（同 Notebook）：HIP 换 block，Triton 的 BLOCK、num_warps 各换三个。 */
export const HIP_BLOCKS = [32, 64, 128, 256, 512, 1024] as const
export const TRITON_BLOCKS = [256, 1024, 4096] as const
export const TRITON_WARPS = [1, 4, 16] as const
/** Notebook 的默认配置：HIP 每组 256 个线程（%%hip 的默认 block），Triton BLOCK = 1024、num_warps = 4。 */
export const HIP_BLOCK_DEFAULT = 256
export const TRITON_BLOCK_DEFAULT = 1024

/** 「组数定死以后」一段：组数是 CU 数的几倍（同 Notebook）。 */
export const FIXED_MULTIPLES = [1, 4, 16, 64] as const
/** 挑战：★3 的 one 每个 CU 1 组，★2 的 four 每个 CU 4 组。 */
export const CHALLENGE_MULTIPLES = [1, 4] as const
/** 挑战里 Triton 版自动调参的候选可以取的 num_warps：都是 2 的幂。 */
export const TUNE_WARPS = [1, 2, 4, 8, 16] as const

// ── 一张卡：CU 数、一个 CU 最多住几个 wave ────────────────────────────────

const HW = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]

/** 一个 CU 有几条 SIMD、一个 WGP 有几个 CU（hardware.json，出自 RDNA 4 指令集手册）。 */
export const SIMDS_PER_CU = Number(HW.params.simdsPerCu.value)
const CUS_PER_WGP = Number(HW.params.cusPerWgp.value)
/** 每条 SIMD 最多住几个 wave：和新手村模拟器同一个数（SIM_PARAMS.waveSlots）。 */
export const SLOTS_PER_SIMD = SIM_PARAMS.waveSlots
/** 一个 CU 最多住几个 wave。 */
export const SLOTS_PER_CU = SLOTS_PER_SIMD * SIMDS_PER_CU

/**
 * 这套规则只管 RDNA 2 起的卡（gfx10.3、gfx11、gfx12）：每条 SIMD 16 个 wave 的名额，两个 CU 合成一个 WGP。
 * 更早的 RDNA、CDNA 的数不一样，gfx 代号写法不对也算不了，这些都按本书的卡画。
 */
export function fitsModel(gfx: string): boolean {
  const match = /^gfx(\d+)([0-9a-f])[0-9a-f]$/.exec(gfx)
  if (!match) return false
  const major = Number(match[1])
  return major >= 11 || (major === 10 && Number.parseInt(match[2], 16) >= 3)
}

export interface LaunchDevice {
  name: string
  gfx: string
  cus: number
  /** RDNA 2 起的卡默认 wave 32（同 2-2 的 waveOf）。 */
  wave: 32
  /** 读者导入的卡是 true；本书的卡是 false。 */
  mine: boolean
}

/** 本书的卡（hardware.json）：64 个 CU、wave 32。 */
export const BOOK_DEVICE: LaunchDevice = {
  name: HW.name, gfx: String(HW.params.gfx.value), cus: Number(HW.params.cuCount.value), wave: BOOK_WAVE, mine: false,
}

/**
 * 场景按哪张卡算：导入了「我的 GPU 卡片」，而且是 wave 32 的 RDNA 2 起的卡，就用它的 CU 数；卡片上没有 wave 大小时
 * 按 gfx 代号推（同 2-2 的 waveOf）。别的卡、没导入的，都按本书的卡算。
 */
export function launchDevice(card: Pick<DeviceRecord, 'name' | 'gfx' | 'cus' | 'wave'> | null | undefined): LaunchDevice {
  if (!card || !fitsModel(card.gfx) || !Number.isInteger(card.cus) || card.cus <= 0) return BOOK_DEVICE
  const wave = card.wave === 32 || card.wave === 64 ? card.wave : waveOf(card.gfx)
  if (wave !== 32) return BOOK_DEVICE
  return { name: card.name, gfx: card.gfx, cus: card.cus, wave, mine: true }
}

// ── 一个配置派出去的样子（同 hg.sweep） ──────────────────────────────────

/** HIP 写法：block 是每组线程数，groups 是组数（不写就派满，比派满还多也按派满算，同 %%hip 的 grid_limit）。 */
export interface HipConfig {
  block: number
  groups?: number
}

/** Triton 写法：BLOCK 是每块几个元素，num_warps 是一个 program 几个 wave（不写是 4），programs 是组数（不写就派满）。 */
export interface TritonConfig {
  BLOCK: number
  num_warps?: number
  programs?: number
}

export type LaunchConfig = HipConfig | TritonConfig

export interface LaunchShape {
  /** 组数（Triton：program 数）。 */
  groups: number
  /** 每组线程数。 */
  threads: number
  /** 每组几个 wave。 */
  waves: number
  /** 一共派出几个 wave。 */
  total: number
  /** 整个 kernel 平均每个 CU 分到几个 wave（hg.sweep 的「每个 CU 分到的 wave」），不是同时住着的。 */
  perCu: number
  /** 平均每个线程算几个元素：n ÷（组数 × 每组线程数），可以小于 1。 */
  perThread: number
}

function positiveInt(value: unknown, what: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value <= 0) {
    throw new Error(`${what}必须是正整数，现在是 ${String(value)}`)
  }
  return value
}

/** 这个配置派出去的样子，算法同 hello_gpu lab.py 的 _launch_shape。 */
export function launchShape(config: LaunchConfig, n: number, cus: number, wave: number): LaunchShape {
  positiveInt(n, '元素个数 n ')
  positiveInt(cus, 'CU 数')
  if (wave !== 32 && wave !== 64) throw new Error(`wave 大小只有 32 和 64 两种，现在是 ${wave}`)
  let threads: number
  let groups: number
  if ('block' in config) {
    threads = positiveInt(config.block, 'block ')
    const full = Math.ceil(n / threads)
    groups = Math.min(config.groups === undefined ? full : positiveInt(config.groups, 'groups '), full)
  } else {
    const block = positiveInt(config.BLOCK, 'BLOCK ')
    threads = positiveInt(config.num_warps ?? TRITON_NUM_WARPS, 'num_warps ') * wave
    groups = config.programs === undefined ? Math.ceil(n / block) : positiveInt(config.programs, 'programs ')
  }
  const waves = Math.ceil(threads / wave)
  return { groups, threads, waves, total: groups * waves, perCu: (groups * waves) / cus, perThread: n / (groups * threads) }
}

export interface Fill {
  /** 平均每个 CU 同时住得下几组：一组的 wave 一起住进去。 */
  groupsAtOnce: number
  /** 平均每个 CU 同时住着几个 wave。 */
  resident: number
  /** 住了几成：resident ÷ 一个 CU 最多住的。 */
  ratio: number
  /** 一共派出的 wave 是整张卡同时住得下的几倍；小于 1 时，有空位一直空着。 */
  times: number
}

/**
 * 派出去的 wave 住进 CU 的样子（wave 32）：wave 够多时每个 CU 住满整组；不够时平均分，住不满。
 * 住得下几组按模拟器的占用率规则算（见文件头），寄存器按最少算（vgprs = 1），只看 wave 的名额和组数上限。
 */
export function fillOf(shape: LaunchShape, cus: number): Fill {
  const groupsAtOnce = occupancy({ vgprs: 1, block: shape.threads, wave: 32 }).blocks / CUS_PER_WGP
  const resident = Math.min(groupsAtOnce * shape.waves, shape.total / cus)
  return { groupsAtOnce, resident, ratio: resident / SLOTS_PER_CU, times: shape.total / (cus * SLOTS_PER_CU) }
}

// ── 组数定死以后：写到了几个，循环要几轮 ─────────────────────────────────

/** HIP 版定死组数时每组 256 个线程，Triton 版每块 1024 个元素（同 Notebook）。 */
export const FIXED_GROUP_ELEMENTS: Readonly<Record<Route, number>> = { hip: HIP_BLOCK_DEFAULT, triton: TRITON_BLOCK_DEFAULT }

export interface Coverage {
  /** 一轮盖住几个元素：组数 × 每组管的元素（HIP 是每组的线程数，Triton 是 BLOCK）。 */
  perRound: number
  /** 写到了几个元素。 */
  written: number
  /** 没写到几个（hg.sweep 报的「有 k/n 个元素没写到」）。 */
  missing: number
  /** 一个线程（Triton：一个 program）最多算几轮；没补循环时是 1。 */
  rounds: number
}

/** 组数定死、每组管 perGroup 个元素：一个线程只算一个（looped = false），或者补上循环。 */
export function coverage(n: number, groups: number, perGroup: number, looped: boolean): Coverage {
  positiveInt(n, '元素个数 n ')
  const perRound = positiveInt(groups, '组数') * positiveInt(perGroup, '每组管的元素')
  const rounds = looped ? Math.ceil(n / perRound) : 1
  const written = looped ? n : Math.min(n, perRound)
  return { perRound, written, missing: n - written, rounds }
}

// ── 启动配置：写错了，在哪一步报出来 ──────────────────────────────────────

/** ok 过；cached 用缓存，这回没编译；error 在这一步报错；fault 在这一步出了错，这一步不报；skip 没走到。 */
export type StepStatus = 'ok' | 'cached' | 'error' | 'fault' | 'skip'

export interface LaunchStep {
  label: string
  /** 这一步在做什么。 */
  what: string
}

export interface LaunchCase {
  id: string
  /** 旋钮上的字。 */
  label: string
  /** 这次启动怎么写的（等宽显示）。 */
  code: string
  /** 每一步的结果，和 LAUNCH_STEPS 一一对应。 */
  steps: readonly StepStatus[]
  /** 现象：Notebook 里看到什么。 */
  seen: string
  why: string
  /** 怎么改；配置对的那几种没有。 */
  fix?: string
}

export const LAUNCH_STEPS: Readonly<Record<Route, readonly LaunchStep[]>> = {
  hip: [
    { label: '编译', what: '运行 %%hip 单元时' },
    { label: '启动前检查', what: 'hello_gpu 查 block 的上限' },
    { label: '启动', what: '排进 stream，hipGetLastError' },
    { label: 'GPU 上算', what: 'CPU 已经往下走了' },
    { label: '同步', what: '等算完，再读结果' },
  ],
  triton: [
    { label: '查选项', what: 'num_warps 这些启动选项' },
    { label: '编译', what: '第一次用这组 BLOCK、num_warps' },
    { label: '启动', what: '排进当前的 stream' },
    { label: 'GPU 上算', what: 'CPU 已经往下走了' },
    { label: '同步', what: '等算完，再读结果' },
  ],
}

export const LAUNCH_CASES: Readonly<Record<Route, readonly LaunchCase[]>> = {
  hip: [
    {
      id: 'ok',
      label: '配置对',
      code: 'vector_add<<<(n + 255) / 256, 256, 0, side>>>(…)',
      steps: ['ok', 'ok', 'ok', 'ok', 'ok'],
      seen: 'torch.equal 是 True。',
      why: '启动交出去就返回，CPU 接着往下走；同步时等 GPU 算完，才读得到结果。',
    },
    {
      id: 'block',
      label: 'block = 2048',
      code: 'vector_add<<<(n + 2047) / 2048, 2048, 0, side>>>(…)',
      steps: ['ok', 'error', 'skip', 'skip', 'skip'],
      seen: `报错 block must be between 1 and ${HIP_MAX_THREADS} on this GPU，kernel 没有启动。`,
      why: `hello_gpu 启动前用 hipDeviceGetAttribute 查出这张卡一组最多几个线程（HIP 文档：通常是 ${HIP_MAX_THREADS} 个），超了就不启动。`,
      fix: `block 取 ${HIP_MAX_THREADS} 以内，最好是 wave 大小的整数倍。自己写三尖括号时没人替你查，启动后紧跟着调用 hipGetLastError。`,
    },
    {
      id: 'no-wait',
      label: '不等 stream',
      code: 'with torch.cuda.stream(side): vector_add(x, y, out=out)  # 前后都没有 wait_stream',
      steps: ['ok', 'ok', 'ok', 'fault', 'ok'],
      seen: '不报错。torch.equal 可能是 True，也可能是 False。',
      why: '不同 stream 之间不保证先后：side 上的 vector_add 可能在 x、y 生成好之前就读，默认 stream 上的比较也可能在 out 写完之前就读。',
      fix: '谁要用谁的结果，就让谁等：两头各一个 wait_stream，HIP 里是 hipStreamWaitEvent。',
    },
    {
      id: 'fault',
      label: '读到没分配的地址',
      code: '// kernel 里的下标算错，读到没分配的地址',
      steps: ['ok', 'ok', 'ok', 'error', 'skip'],
      seen: '启动这一行照常返回。GPU 一读到没分配的地址，进程就被结束：先打印 Memory access fault by GPU …，Notebook 的内核随即死掉，等不到同步那一行。',
      why: 'hipGetLastError 只查启动本身。HIP 文档的例子在 hipDeviceSynchronize 这一步查运行中的错，可这种错 ROCm 不等同步：GPU 出错时就打印出错的地址和 kernel 的名字，再结束整个进程。',
      fix: '照报错里的 kernel 名字找到那个 kernel，查它的下标；重启内核，从头运行。',
    },
  ],
  triton: [
    {
      id: 'ok',
      label: '第一次启动',
      code: 'vector_add(x, y, out, BLOCK=1024, num_warps=4)',
      steps: ['ok', 'ok', 'ok', 'ok', 'ok'],
      seen: 'torch.equal 是 True。',
      why: '第一次用这组 BLOCK、num_warps，先编译一份存进缓存，再启动。',
    },
    {
      id: 'again',
      label: '同一组再启动',
      code: 'vector_add(x, y, out, BLOCK=1024, num_warps=4)',
      steps: ['ok', 'cached', 'ok', 'ok', 'ok'],
      seen: 'torch.equal 是 True，这回没有编译。',
      why: '缓存里有这一组，直接启动。换一个 BLOCK 或 num_warps，就要另编一份。',
    },
    {
      id: 'block',
      label: 'BLOCK = 1000',
      code: 'vector_add(x, y, out, BLOCK=1000)',
      steps: ['ok', 'error', 'skip', 'skip', 'skip'],
      seen: '编译报错，指着 kernel 里 tl.arange 那一行。',
      why: 'BLOCK 是 tl.constexpr，编译时就要定下来；tl.arange 的长度必须是 2 的幂。',
      fix: 'BLOCK 取 2 的幂，例如 1024。',
    },
    {
      id: 'warps',
      label: 'num_warps = 3',
      code: 'vector_add(x, y, out, num_warps=3)',
      steps: ['error', 'skip', 'skip', 'skip', 'skip'],
      seen: '报错 num_warps must be a power of 2，还没开始编译。',
      why: 'Triton 的 AMD 后端编译前先查选项：num_warps 必须是 2 的幂。',
      fix: 'num_warps 取 1、2、4、8、16 这样的 2 的幂。',
    },
    {
      id: 'fault',
      label: '读到没分配的地址',
      code: '# kernel 里的偏移算错，读到没分配的地址',
      steps: ['ok', 'ok', 'ok', 'fault', 'ok'],
      seen: '哪一步都不报错，结果却是错的。参考机器上偏移多加了 $2^{36}$ 个元素，读到的还是原来那个位置的数。',
      why: 'Triton 3.8.0 的 AMD 后端默认把读写编成 buffer 指令（2-2 关讲过），越界的读不出错。设环境变量 AMDGCN_USE_BUFFER_OPS=0 关掉它再跑，就和 HIP 版一样：GPU 读到没分配的地址，进程被结束。',
      fix: '不报错的错只能靠校验查出来：多换几种长度和参考答案比（hg.check），越界写加上护栏（guard=True）。',
    },
  ],
}

/** 这一种情况在第几步报错、第几步出错（从 0 数）；没有就是 -1。 */
export function caseMarks(c: Pick<LaunchCase, 'steps'>): { reported: number; fault: number } {
  return { reported: c.steps.indexOf('error'), fault: c.steps.indexOf('fault') }
}
