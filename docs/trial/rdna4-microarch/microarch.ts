/**
 * 3-1 RDNA4 微架构深入：可交互剖面图的部件（纯数据和纯函数，单测在 scripts/tests/trial-rdna4-microarch.test.mjs）。
 *
 * 剖面图分三层：芯片、WGP、SIMD。每个部件写它是什么、管什么（作用）、哪些指令用到它，参数和出处一律从
 * hardware.json 读（09 第 4 节），这里不手写硬件数字。有几个数是用参数乘出来的（WGP 个数、一条 SIMD 的 VGPR 行数、
 * 按两排 FMA 算的 FP32 峰值……），在页面上标「推算」，算法写在 numbersOf，单测核对它们和另一份出处对得上。
 *
 * 出处的简称：ISA 是 RDNA4 指令集手册，HC2025 是 AMD 在 Hot Chips 2025 的 RDNA 4 报告，规格表是 ROCm 文档的
 * GPU 规格表（hardware.json 的 sources 里有全名和链接）。
 */
import {
  DEFAULT_DEVICE_ID, HARDWARE_DEVICES, formatParam, sourceOf, type HardwareDevice,
} from '../../course/hardware.ts'

export type Level = 'chip' | 'wgp' | 'simd'

export const LEVELS: readonly { value: Level; label: string }[] = [
  { value: 'chip', label: '芯片' },
  { value: 'wgp', label: 'WGP' },
  { value: 'simd', label: 'SIMD' },
]

/** 部件的大类，图上按它配色、写图例：分组、算的、寄存器、缓存和访存、调度。 */
export type Kind = 'group' | 'compute' | 'register' | 'memory' | 'control'

export const KINDS: readonly { value: Kind; label: string }[] = [
  { value: 'group', label: '分组' },
  { value: 'compute', label: '运算单元' },
  { value: 'register', label: '寄存器' },
  { value: 'memory', label: '缓存与访存' },
  { value: 'control', label: '调度' },
]

/** 一个 32 位寄存器占 4 字节（ISA 3.1 节表 4：VGPR、SGPR 都是 32 位）。 */
export const BYTES_PER_REGISTER = 4
/** 一次 FMA（乘加）记 2 次浮点运算。 */
export const FLOPS_PER_FMA = 2

/** 部件说明里「这些数从哪来」的一行：hardware.json 的一个参数。 */
export interface Fact {
  key: string
  label: string
  /** 写成一句话里的样子：「192 KB」「[待实测]」。 */
  text: string
  /** 出处的标题和链接；值是「[待实测]」时没有。 */
  from: string
  url?: string
  where?: string
}

/** 用参数乘出来的数：页面上标「推算」，how 写怎么算的。 */
export interface Derived {
  label: string
  text: string
  how: string
}

export interface Part {
  id: string
  level: Level
  kind: Kind
  /** 图上的中文名。 */
  name: string
  /** 官方资料里的叫法。 */
  en: string
  /** 作用：一两句，带出处。 */
  role: string
  /** 用到它的指令（举例，助记符照 ISA 第 16 章）。 */
  instrs: readonly string[]
  /** hardware.json 的键，按显示顺序。 */
  params: readonly string[]
  derived?: readonly Derived[]
  /** 点开以后能剖开到哪一层。 */
  zoom?: Level
  /** 后面哪一关细讲：outline.json 的关卡 id。 */
  more?: string
}

/** 剖面图要用的数：都从 hardware.json 来，缺了就报错（数据写错了，图画不出来）。 */
export interface Numbers {
  cus: number
  cusPerWgp: number
  simdsPerCu: number
  lanes: number
  shaderEngines: number
  wgps: number
  simdsPerWgp: number
  wgpsPerEngine: number
  /** 两排向量 ALU 加起来，一条 SIMD 一个周期最多做几次 FMA。 */
  fmaPerSimd: number
  /** 一条 SIMD 的 VGPR 能排几行（每行是 32 个 lane 各一个 32 位寄存器）。 */
  vgprRows: number
  /** 一个 WGP 的 VGPR、SGPR、所有 CU 的 L0 加起来，单位同各自的参数（KB）。 */
  vgprPerWgp: number
  sgprPerWgp: number
  l0Sum: number
  /** 按两排 FMA、加速频率算的 FP32 峰值，TFLOPS。 */
  peakTflops: number
}

export function numbersOf(device: HardwareDevice): Numbers {
  const n = (key: string): number => {
    const value = device.params[key]?.value
    if (typeof value !== 'number') throw new Error(`hardware.json 里 ${device.name} 缺少 ${key}，剖面图画不出来`)
    return value
  }
  const cus = n('cuCount')
  const cusPerWgp = n('cusPerWgp')
  const simdsPerCu = n('simdsPerCu')
  const lanes = n('lanesPerSimd')
  const wgps = cus / cusPerWgp
  const simdsPerWgp = cusPerWgp * simdsPerCu
  const fmaPerSimd = n('valuFma') + n('valuFmaInt')
  return {
    cus,
    cusPerWgp,
    simdsPerCu,
    lanes,
    shaderEngines: n('shaderEngines'),
    wgps,
    simdsPerWgp,
    wgpsPerEngine: wgps / n('shaderEngines'),
    fmaPerSimd,
    vgprRows: (n('vgprPerSimd') * 1024) / (lanes * BYTES_PER_REGISTER),
    vgprPerWgp: n('vgprPerSimd') * simdsPerWgp,
    sgprPerWgp: n('sgprPerSimd') * simdsPerWgp,
    l0Sum: n('l0PerCu') * cus,
    // 加速频率的单位是 MHz：乘 1e6 是每秒的周期数，再除以 1e12 得 TFLOPS。
    peakTflops: (cus * simdsPerCu * fmaPerSimd * FLOPS_PER_FMA * n('boostClock')) / 1e6,
  }
}

/** 本书那张卡（RX 9070 XT）。 */
export const BOOK = HARDWARE_DEVICES[DEFAULT_DEVICE_ID]
export const N = numbersOf(BOOK)

const v = (key: string) => formatParam(BOOK.params[key])
const unit = (key: string) => BOOK.params[key]?.unit ?? ''

/** 部件，按层、按图上从上到下、从左到右的顺序（键盘方向键也按这个顺序走）。文字里的数都从 hardware.json 和 N 来。 */
export const PARTS: readonly Part[] = [
  // ── 芯片 ──
  {
    id: 'engine', level: 'chip', kind: 'group', name: '着色器引擎', en: 'Shader Engine',
    role: `芯片按着色器引擎分成 ${N.shaderEngines} 块，每块里排着一组 WGP（HC2025 第 16 页），还带着光栅化、渲染后端这些画图用的部件（第 3 页），本书用不到。`,
    instrs: [],
    params: ['shaderEngines'],
    derived: [{ label: '每个着色器引擎的 WGP', text: `${N.wgpsPerEngine} 个`, how: `$${N.wgps} \\text{ 个 WGP} / ${N.shaderEngines} \\text{ 个着色器引擎}$` }],
  },
  {
    id: 'wgp', level: 'chip', kind: 'group', name: 'WGP', en: 'Work-Group Processor',
    role: '计算的基本单位：标量和向量 ALU、存储，还有 LDS 和标量缓存，都在里面；也叫「双 CU」（ISA 1.1 节表 2：Double Compute Unit）。一个 work-group 的 wave 全都派到同一个 WGP 上（ISA 2.3 节）。',
    instrs: [],
    params: ['cusPerWgp', 'cuCount'],
    derived: [{ label: 'WGP 个数', text: `${N.wgps} 个`, how: `$${N.cus} \\text{ 个 CU} / \\text{每个 WGP } ${N.cusPerWgp} \\text{ 个}$` }],
    zoom: 'wgp',
  },
  {
    id: 'l2', level: 'chip', kind: 'memory', name: 'L2 缓存', en: 'L2 cache',
    role: '所有 WGP 共用的读写缓存，原子操作也在这里完成（ISA 1.2.3 节：a read/write cache with atomic units）。WGP 里的缓存没命中，就到这里找（ISA 1.2.2 节图 2）。',
    instrs: ['global_load_b32', 'global_atomic_add_u32'],
    params: ['l2Cache'],
  },
  {
    id: 'infinity', level: 'chip', kind: 'memory', name: 'Infinity Cache', en: 'AMD Infinity Cache',
    role: 'L2 后面、显存前面的最后一级缓存：HC2025 第 16 页的数据流图里，L2 出来经过 Infinity Fabric，先到这一级（LLC，last level cache），再到显存控制器。在这里命中，就不用去显存。',
    instrs: [],
    params: ['infinityCache'],
  },
  {
    id: 'vram', level: 'chip', kind: 'memory', name: '显存', en: 'GDDR6 memory',
    role: '芯片外面的大仓库：kernel 的输入、输出都在这里。一路上的缓存都没命中，才来这里取。',
    instrs: [],
    params: ['vramSize', 'vramType', 'memoryBusWidth', 'memoryBandwidth'],
  },

  // ── WGP ──
  {
    id: 'cu', level: 'wgp', kind: 'group', name: 'CU', en: 'Compute Unit',
    role: `WGP 的一半，里面 ${N.simdsPerCu} 条 SIMD 合用一条通往内存的路（ISA 1.1 节表 2：share one path to memory），就是这个 CU 的读写单元和 L0。`,
    instrs: [],
    params: ['cusPerWgp', 'simdsPerCu'],
  },
  {
    id: 'simd', level: 'wgp', kind: 'group', name: 'SIMD', en: 'SIMD32',
    role: `执行 wave 指令的单元，一次 ${N.lanes} 个 lane（ISA 1.1 节表 2），有自己的调度器、标量单元和两块寄存器（HC2025 第 5 页）。WGP 模式下，一个 work-group 的 wave 可以分到 ${N.simdsPerWgp} 条 SIMD 上；CU 模式只用一个 CU 的 ${N.simdsPerCu} 条（ISA 2.3 节）。`,
    instrs: [],
    params: ['simdsPerCu', 'lanesPerSimd', 'waveSizes'],
    zoom: 'simd',
  },
  {
    id: 'lsu', level: 'wgp', kind: 'memory', name: '读写单元', en: 'Load/Store',
    role: '向量访存从这里发往 L0：一个 wave 的每个 lane 各给一个地址，各收各的数据（ISA 第 2 章：Each work-item supplies its own memory address）。旁边的纹理单元（Texture）给画图采样用。',
    instrs: ['global_load_b32', 'global_store_b32', 'buffer_load_b32'],
    params: [],
  },
  {
    id: 'l0', level: 'wgp', kind: 'memory', name: 'L0 缓存', en: 'L0 cache',
    role: `这个 CU 的 ${N.simdsPerCu} 条 SIMD 读写显存都先经过它（HC2025 第 5 页：每个 CU 一块）。`,
    instrs: ['global_load_b32', 'buffer_load_b32'],
    params: ['l0PerCu', 'l0Total'],
    derived: [{ label: '全部 CU 的 L0 加起来', text: `${N.l0Sum} ${unit('l0PerCu')}`, how: `$${N.cus} \\text{ 个 CU} \\times \\text{${v('l0PerCu')}}$，和 HC2025 第 3 页的 ${v('l0Total')} 对得上` }],
  },
  {
    id: 'icache', level: 'wgp', kind: 'memory', name: '指令缓存', en: 'Shader Instruction Cache',
    role: `${N.simdsPerWgp} 条 SIMD 的指令都从这里取，只读（ISA 1.2.3 节：provides shader instructions to each SIMD）。kernel 跑起来以后，硬件自己把指令取进缓存，软件不用管（ISA 1.2.1 节）。`,
    instrs: [],
    params: ['instructionCache'],
  },
  {
    id: 'scache', level: 'wgp', kind: 'memory', name: '标量缓存', en: 'Scalar Cache',
    role: '标量访存经过它，数据直接进 SGPR（ISA 第 8 章），kernel 参数就是这样读进来的。只读，而且和 L0、L2 这些向量缓存不保持一致（ISA 5.7.1.1 节）。',
    instrs: ['s_load_b128', 's_buffer_load_b32'],
    params: ['scalarCache'],
  },
  {
    id: 'lds', level: 'wgp', kind: 'memory', name: 'LDS', en: 'Local Data Share',
    role: `同一个 work-group 的线程在这里交换数据，分成 ${v('ldsBanks')} bank（ISA 1.2.2.1 节）。一个 work-group 最多申请 ${v('ldsPerBlock')}；CU 模式下它分成上下两半，各给一个 CU 用（ISA 2.3 节）。`,
    instrs: ['ds_load_b32', 'ds_store_b32'],
    params: ['ldsPerWgp', 'ldsPerBlock', 'ldsBanks'],
    more: 'trial-memory-advanced',
  },

  // ── SIMD ──
  {
    id: 'scheduler', level: 'simd', kind: 'control', name: '调度器', en: 'Scheduler',
    role: '每个周期从这条 SIMD 上准备好的 wave 里挑一个，把它的下一条指令发出去；优先级一样时看 wave 的年龄（ISA 5.2 节表 18 的 S_SETPRIO）。下面的探索二一个周期一个周期地看。',
    instrs: ['s_setprio'],
    params: [],
  },
  {
    id: 'vgpr', level: 'simd', kind: 'register', name: 'VGPR', en: 'Vector GPR',
    role: `向量寄存器，每个 lane 一份（ISA 1.1 节表 2：private to each work-item）。一个 wave 最多用 ${v('vgprsPerThread')}（ISA 3.3.2.1 节），这条 SIMD 上的 wave 合用这一块。`,
    instrs: ['v_add_f32', 'global_load_b32'],
    params: ['vgprPerSimd', 'vgprsPerThread', 'vgprFile'],
    derived: [
      { label: '一条 SIMD 的 VGPR 行数', text: `${N.vgprRows} 行`, how: `$\\frac{\\text{${v('vgprPerSimd')}}}{${N.lanes} \\text{ 个 lane} \\times ${BYTES_PER_REGISTER} \\text{ 字节}}$；ISA 3.3.2.1 节也提到，有的设备每条 SIMD 有 ${N.vgprRows} 个 VGPR` },
      { label: '一个 WGP 的 VGPR 加起来', text: `${N.vgprPerWgp} ${unit('vgprPerSimd')}`, how: `$${N.simdsPerWgp} \\text{ 条 SIMD} \\times \\text{${v('vgprPerSimd')}}$，和规格表的 ${v('vgprFile')} 对得上` },
    ],
    more: 'trial-occupancy',
  },
  {
    id: 'valu', level: 'simd', kind: 'compute', name: '向量 ALU · FMA', en: 'Arithmetic Logic Units (FMA)',
    role: `v_ 开头的向量运算在这里做：一次 ${N.lanes} 个 lane，每个 lane 各算各的。`,
    instrs: ['v_add_f32', 'v_fmac_f32'],
    params: ['valuFma', 'lanesPerSimd'],
  },
  {
    id: 'valu2', level: 'simd', kind: 'compute', name: '向量 ALU · FMA/INT', en: 'Arithmetic Logic Units (FMA/INT)',
    role: `第二排，浮点和整数都能算。两排一起忙，一条 SIMD 一个周期做 ${N.fmaPerSimd} 次 FMA。让一个 wave 同时用上两排的写法是 VOPD：一条指令装两个互不相干的运算，只能在 wave32 里用（ISA 7.8 节）。`,
    instrs: ['v_add_nc_u32', 'v_dual_fmac_f32'],
    params: ['valuFmaInt', 'peakFp32', 'boostClock'],
    derived: [{
      label: '按两排算的 FP32 峰值',
      text: `${N.peakTflops.toFixed(1)} TFLOPS`,
      how: `$${N.cus} \\text{ 个 CU} \\times ${N.simdsPerCu} \\text{ 条 SIMD} \\times ${N.fmaPerSimd} \\text{ 次 FMA} \\times ${FLOPS_PER_FMA} \\text{ 次浮点运算} \\times \\text{${v('boostClock')}}$，和产品页的 ${v('peakFp32')} 对得上`,
    }],
  },
  {
    id: 'tlu', level: 'simd', kind: 'compute', name: '超越函数单元', en: 'Transcendental Logic Units',
    role: `sin、cos、exp、log、rcp、rsq、sqrt 这些超越函数在这里算（ISA 5.8 节列的 transcendental 指令）。只有 ${v('tluPerSimd')}，是一排向量 ALU 的 1/${N.lanes / Number(BOOK.params.tluPerSimd.value)}。`,
    instrs: ['v_exp_f32', 'v_sin_f32', 'v_rcp_f32'],
    params: ['tluPerSimd'],
  },
  {
    id: 'matrix', level: 'simd', kind: 'compute', name: '矩阵单元', en: 'Matrix Accelerator',
    role: '一条 WMMA 指令在这里算一小块矩阵乘，矩阵的数也放在 VGPR 里。怎样用它逼近峰值，是 GEMM 那两关的事。',
    instrs: ['v_wmma_f32_16x16x16_f16'],
    params: [],
    more: 'trial-gemm-matrix-cores',
  },
  {
    id: 'sgpr', level: 'simd', kind: 'register', name: 'SGPR', en: 'Scalar GPR',
    role: `标量寄存器，每个 wave 一份，全队共用（ISA 1.1 节表 2：shared by work-items in each wave）。每个 wave 固定分到 ${v('sgprsPerWave')}（ISA 3.3.1.1 节）；向量比较的结果 VCC 也存在这里。v_ 指令也能直接读它。`,
    instrs: ['s_load_b128', 's_add_co_u32'],
    params: ['sgprPerSimd', 'sgprsPerWave', 'sgprFile'],
    derived: [
      { label: '一个 WGP 的 SGPR 加起来', text: `${N.sgprPerWgp} ${unit('sgprPerSimd')}`, how: `$${N.simdsPerWgp} \\text{ 条 SIMD} \\times \\text{${v('sgprPerSimd')}}$，和规格表的 ${v('sgprFile')} 对得上` },
    ],
  },
  {
    id: 'salu', level: 'simd', kind: 'compute', name: '标量单元', en: 'Scalar ALU',
    role: '一个 wave 只算一份的指令在这里算：循环计数、地址基址、比较和跳转，控制流都归它（ISA 1.1 节表 2：operates on one value per wave and manages all control flow）。',
    instrs: ['s_add_co_u32', 's_cmp_lt_u32', 's_cbranch_scc1'],
    params: [],
  },
]

/** 一层里的部件，按图上的顺序。 */
export function partsAt(level: Level): Part[] {
  return PARTS.filter((p) => p.level === level)
}

/** 一个部件的参数和出处。 */
export function factsOf(part: Part, device: HardwareDevice = BOOK): Fact[] {
  return part.params.map((key) => {
    const param = device.params[key]
    if (!param) throw new Error(`hardware.json 里 ${device.name} 没有 ${key}（部件 ${part.id} 要用）`)
    const source = sourceOf(param)
    return {
      key,
      label: param.label,
      text: formatParam(param),
      from: source?.title ?? '',
      url: source?.url,
      where: param.where,
    }
  })
}

/** 在一层里按方向键走：→ ↓ 下一个，← ↑ 上一个（到头回到另一头），Home / End 跳到两端；别的键不动。 */
export function stepPart(level: Level, id: string, key: string): string {
  const ids = partsAt(level).map((p) => p.id)
  const at = Math.max(0, ids.indexOf(id))
  if (key === 'Home') return ids[0]
  if (key === 'End') return ids[ids.length - 1]
  if (key === 'ArrowRight' || key === 'ArrowDown') return ids[(at + 1) % ids.length]
  if (key === 'ArrowLeft' || key === 'ArrowUp') return ids[(at - 1 + ids.length) % ids.length]
  return ids[at]
}
