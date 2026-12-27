<script setup lang="ts">
/**
 * 3-4 探索二「寄存器多了会怎样」（关卡自己的 scenes，不用登记组件）。
 *
 * 换配置，看编译器给每个 wave 几个 VGPR、要的超出预算时存进多少 scratch、一条 SIMD 住几个 wave、每个 lane 在路上的读。
 * HIP 路线换常数 C 和 launch bounds，Triton 路线换 BLOCK、num_warps、num_stages。数据是 samples.json：Notebook 里的
 * add_batch 在参考机器上为 gfx1201 编出的编译输出，按 hg.occupancy 的算法读出来。预算按 occupancy.ts 的 hipBudget、
 * tritonBudget 算（同 LLVM 的规则，单测核对每一份样例：用了 scratch 的都正好用满预算）；住几个 wave 按整组算，
 * 编译器写在汇编里的数不一样时写出来。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { plainText } from '@course/richText.ts'
import {
  ARCH, HIP_BLOCK, HIP_BOUNDS, HIP_CS, HIP_WAVES_PER_GROUP, LANES, LIMITER_NAMES, LOADCNT_MAX, MAX_VGPRS, SIMDS_PER_WGP,
  THREADS_PER_GROUP, TRITON_BLOCKS, TRITON_STAGES, TRITON_WARPS, VGPRS_PER_SIMD, VGPR_GRANULE, WAVE_SLOTS, boundsText,
  bytesText, hipBudget, hipRow, neededOf, occupancyOf, tritonBudget, tritonRow, wavesText, type Route,
} from '../occupancy.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`

// HIP：常数 C 和 launch bounds；Triton：BLOCK、num_warps、num_stages。默认值能跑，但住得不满。
const c = ref(32)
const boundsKey = ref('none')
const BOUND_OPTIONS = HIP_BOUNDS.map((b) => ({ value: b ? b.join(',') : 'none', label: b ? `(${b.join(', ')})` : '不写' }))
const block = ref(4096)
const warps = ref(1)
const stages = ref(1)

const bounds = computed(() => HIP_BOUNDS.find((b) => (b ? b.join(',') : 'none') === boundsKey.value) ?? null)
const row = computed(() => (props.route === 'hip' ? hipRow(c.value, bounds.value) : tritonRow(block.value, warps.value, stages.value)))
const budget = computed(() => (props.route === 'hip' ? hipBudget(bounds.value) : tritonBudget(warps.value)))
const wavesPerGroup = computed(() => (props.route === 'hip' ? HIP_WAVES_PER_GROUP : warps.value))
const occ = computed(() => occupancyOf({ vgpr: row.value.vgpr, wavesPerGroup: wavesPerGroup.value, lds: row.value.lds }))
const needed = computed(() => neededOf(row.value))
const spilledRegs = computed(() => needed.value - row.value.vgpr)

const configText = computed(() => (props.route === 'hip'
  ? `$C = ${c.value}$，${boundsText(bounds.value)}`
  : `\`BLOCK = ${block.value}\`，\`num_warps = ${warps.value}\`，\`num_stages = ${stages.value}\``))

/** 预算为什么是这个数：一组最多的 wave 平均分到一个 WGP 的 4 条 SIMD，每条都要住得下（hipBudget、tritonBudget 的算法）。 */
const budgetWhy = computed(() => {
  const perSimd = (threads: number) => Math.ceil(threads / LANES / SIMDS_PER_WGP)
  if (props.route === 'triton') {
    return `一个 program 一组，${warps.value} 个 wave；每条 SIMD 只要住得下 ${perSimd(warps.value * LANES)} 个，预算是一个 wave 的上限 ${MAX_VGPRS}。`
  }
  const b = bounds.value
  if (!b) {
    const n = perSimd(THREADS_PER_GROUP)
    return `没写 launch bounds：hipcc 按一组最多 ${THREADS_PER_GROUP} 个线程（${THREADS_PER_GROUP / LANES} 个 wave）算，每条 SIMD 要住得下 ${n} 个，$${VGPRS_PER_SIMD} / ${n} = ${budget.value}$。`
  }
  if (b.length === 1) {
    return `一组最多 ${b[0]} 个线程（${b[0] / LANES} 个 wave），每条 SIMD 只要住得下 ${perSimd(b[0])} 个，预算到了一个 wave 的上限 ${MAX_VGPRS}。`
  }
  return `还要求每条 SIMD 至少住 ${b[1]} 个 wave：$${VGPRS_PER_SIMD} / ${b[1]} = ${Math.floor(VGPRS_PER_SIMD / b[1])}$，按 ${VGPR_GRANULE} 个一块往下取，是 ${budget.value}。`
})

/** VGPR 条：0 到 256（一个 wave 的上限）。用了的、按块凑整多分的、预算线各占几成。 */
const pct = (n: number) => `${Math.min(100, (n / MAX_VGPRS) * 100)}%`
const allocShown = computed(() => Math.min(row.value.alloc, MAX_VGPRS))

const occText = computed(() => {
  const o = occ.value
  const names = o.limiter.map((k) => LIMITER_NAMES[k]).join('、')
  const head = `一条 SIMD 平均住 ${wavesText(o.waves)} 个 wave（卡在 ${names}）`
  const compiler = row.value.compiler
  if (compiler === null || compiler === o.waves) return `${head}；编译器在汇编里写的也是 ${o.waves}。`
  return `${head}；编译器在汇编里写的是 ${compiler}：它只看一条 SIMD 放得下几个，没按一组 ${wavesPerGroup.value} 个 wave 整组算。`
})

const inflightText = computed(() => {
  const { inflight, inflightLoads } = row.value
  const head = `每个 lane 同时在路上的读：${bytesText(inflight)}（${inflightLoads} 条）`
  if (inflightLoads > LOADCNT_MAX) {
    return `${head}。可一个 wave 最多同时记 ${LOADCNT_MAX} 条读（LOADcnt），多出来的要等前面的回来。`
  }
  return `${head}；住满 ${wavesText(occ.value.waves)} 个 wave 时，一条 SIMD 同时 ${bytesText(occ.value.waves * LANES * inflight)}。`
})

const readout = computed(() => {
  const r = row.value
  const head = `${configText.value}：预算 ${budget.value} 个 VGPR，`
  const body = r.scratch
    ? `编译器用了 ${r.vgpr} 个，放不下的值存进 scratch，每个 lane ${r.scratch} 字节（${spilledRegs.value} 个寄存器那么多），汇编里多了 ${r.scratchOps} 条 scratch_ 指令。`
    : `用了 ${r.vgpr} 个，放得下，没有 scratch。`
  return `${head}${body}一条 SIMD 住 ${wavesText(occ.value.waves)} 个 wave。`
})
</script>

<template>
  <section class="rb" :aria-labelledby="titleId">
    <header class="rb__head">
      <span class="rb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rb__title">寄存器多了会怎样：<RichText :text="route === 'hip' ? '`C` 和 launch bounds' : '`BLOCK`、`num_warps`、`num_stages`'" /></strong>
      <span class="rb__tag">参考机器上编的</span>
    </header>
    <p v-if="route === 'hip'" class="rb__rules">add_batch 一圈每个线程先读 <RichText text="$C$" /> 个 <code>a</code>、<RichText text="$C$" /> 个 <code>b</code>，再一起加、写，按每组 {{ HIP_BLOCK }} 个线程（{{ HIP_WAVES_PER_GROUP }} 个 wave）算。数据是这份源码在参考机器上为 {{ ARCH }} 编出的汇编。</p>
    <p v-else class="rb__rules">add_batch_kernel 一个 program 一圈算 BLOCK 个数，num_warps 个 wave 分着算；num_stages 是循环提前几圈把读发出去。数据是这份源码在参考机器上为 {{ ARCH }} 编出的汇编。</p>

    <div class="rb__knobs">
      <template v-if="route === 'hip'">
        <Knob label="一圈每个线程读几个 `a`" code="C" :options="HIP_CS" v-model="c" />
        <Knob label="launch bounds" code="__launch_bounds__" :options="BOUND_OPTIONS" v-model="boundsKey" />
      </template>
      <template v-else>
        <Knob label="一圈算几个数" code="BLOCK" :options="TRITON_BLOCKS" v-model="block" />
        <Knob label="每个 program 几个 wave" code="num_warps" :options="TRITON_WARPS" v-model="warps" />
        <Knob label="提前几圈发起读取" code="num_stages" :options="TRITON_STAGES" v-model="stages" />
      </template>
    </div>

    <div class="rb__gauge" role="img" :aria-label="plainText(readout)">
      <div class="rb__gauge-head">
        <span>VGPR（每个 lane）</span>
        <span class="rb__gauge-num">{{ row.vgpr }} 个 · 预算 {{ budget }}</span>
      </div>
      <div class="rb__track">
        <span class="rb__fill is-alloc" :style="{ width: pct(allocShown) }" />
        <span class="rb__fill is-used" :class="{ 'is-full': row.scratch > 0 }" :style="{ width: pct(row.vgpr) }" />
        <span class="rb__budget" :style="{ left: pct(budget) }" />
      </div>
      <div class="rb__scale" aria-hidden="true">
        <span>0</span>
        <span>{{ MAX_VGPRS }}（一个 wave 的上限）</span>
      </div>
      <div v-if="row.scratch" class="rb__spill">
        <span class="rb__spill-tag">溢出</span>
        放不下的值（相当于 {{ spilledRegs }} 个寄存器）存进 scratch：每个 lane {{ row.scratch }} 字节，在显存里；汇编里多了 {{ row.scratchOps }} 条 scratch_ 指令。
      </div>
    </div>

    <ul class="rb__facts">
      <li><strong>预算从哪来</strong><RichText :text="budgetWhy" /></li>
      <li><strong>住几个 wave</strong>{{ occText }}</li>
      <li><strong>在路上的读</strong>{{ inflightText }}</li>
    </ul>

    <div class="rb__slots" aria-hidden="true">
      <span v-for="i in WAVE_SLOTS" :key="i" class="rb__slot" :class="{ 'is-on': i <= occ.waves }" />
    </div>

    <p class="rb__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="rb__note">深色是用了的 VGPR，浅色是按 {{ VGPR_GRANULE }} 个一块凑整多分的，竖线是编译器的预算；下面 {{ WAVE_SLOTS }} 格是一条 SIMD 的 wave 槽。在你的卡上，以 Notebook 里 hg.occupancy 打印的为准。</p>
  </section>
</template>

<style scoped>
.rb {
  display: flex;
  flex-direction: column;
  gap: 14px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.rb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rb__rules,
.rb__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.rb__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.rb__gauge {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.rb__gauge-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 4px 12px;
  font-size: 14px;
  font-weight: 600;
}

.rb__gauge-num {
  font-family: var(--hg-font-mono);
}

.rb__track {
  position: relative;
  height: 22px;
  overflow: hidden;
  border-radius: 4px;
  background: var(--hg-surface);
  box-shadow: inset 0 0 0 1px var(--hg-border-strong);
}

.rb__fill {
  position: absolute;
  top: 0;
  bottom: 0;
  left: 0;
}

.rb__fill.is-alloc {
  background: var(--hg-group-3-soft);
}

.rb__fill.is-used {
  background: var(--hg-group-3);
}

.rb__fill.is-used.is-full {
  background: var(--hg-error);
}

.rb__budget {
  position: absolute;
  top: -2px;
  bottom: -2px;
  width: 3px;
  margin-left: -2px;
  background: var(--hg-ink);
}

.rb__scale {
  display: flex;
  justify-content: space-between;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.rb__spill {
  padding: 8px 10px;
  border-left: 3px solid var(--hg-error);
  border-radius: 4px;
  background: var(--hg-error-soft);
  color: var(--hg-ink);
  font-size: 14px;
  line-height: 1.6;
}

.rb__spill-tag {
  margin-right: 6px;
  color: var(--hg-error-ink);
  font-weight: 700;
}

.rb__facts {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
  font-size: 14px;
  line-height: 1.6;
}

.rb__facts li {
  margin: 0;
}

.rb__facts strong {
  margin-right: 8px;
}

.rb__slots {
  display: grid;
  grid-template-columns: repeat(16, minmax(0, 1fr));
  gap: 2px;
}

.rb__slot {
  height: 18px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px var(--hg-border-strong);
}

.rb__slot.is-on {
  background: var(--hg-group-3);
  box-shadow: none;
}

.rb__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}
</style>
