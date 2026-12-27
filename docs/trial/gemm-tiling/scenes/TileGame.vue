<script setup lang="ts">
/**
 * 3-7 探索二「tile 选多大」的 tile 选择游戏（关卡自己的 scenes，不用登记组件）。
 *
 * 委托：给一种大小的矩阵乘挑一种分块。三笔账都要过——LDS 放得下、寄存器放得下、一条 SIMD 平均住得够 WAVE_MIN 个 wave——
 * 过了的里面，复用（算术强度）越高越好。规则和判定都在 gemm.ts 的 judge / bestOf：寄存器、LDS 取编译样例（参考机器上编的），
 * 占用率按 3-4 的规则整组算，再和「组数 × 每组几个 wave ÷ SIMD 数」取小的。
 * route 选旋钮：HIP 版是 Notebook 里的 tiled / double_buf 和 T（每组 256 个线程，BK = 16）；Triton 版是块和 num_warps
 * （BK = 8、num_stages = 1，同 Notebook 动手第二段）。矩阵的大小两条路线共用。「看这一关最好的」把旋钮拨到答案上
 * （探索环节，看答案不影响星级）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  ARCH, BIG, HANDS_ON, HIP_BLOCK, HIP_TS, LDS_PER_GROUP, MAX_VGPRS, SIMDS, SMALL, TINY, TRITON_BK, TRITON_BLOCKS,
  TRITON_WARPS, WAVE_MIN, bestOf, bytesText, hipChoiceOf, judge, kibText, numText, tritonChoiceOf, type Choice, type Route,
} from '../gemm.ts'
import { LDS_PER_WGP, LIMITER_NAMES, wavesText } from '../../occupancy/occupancy.ts'
import { stageById } from '@course/outline.ts'
import { texNumber } from '@course/richText.ts'

const props = defineProps<{ route: Route }>()

/** 占用率、寄存器溢出那一关的编号（由大纲生成）。 */
const OCC_CODE = stageById('trial-occupancy').code

const uid = useId()
const titleId = `${uid}-title`

const SIZE_OPTIONS = [
  { value: BIG, label: `${BIG} 大` },
  { value: HANDS_ON, label: `${HANDS_ON} 动手` },
  { value: SMALL, label: `${SMALL} 小` },
  { value: TINY, label: String(TINY) },
]
const KERNEL_OPTIONS = [
  { value: 'tiled', label: 'tiled（一份）' },
  { value: 'double_buf', label: 'double_buf（两份）' },
]
const T_OPTIONS = HIP_TS.map((t) => ({ value: t, label: `$T = ${t}$` }))
const BLOCK_OPTIONS = TRITON_BLOCKS.map(([bm, bn], i) => ({ value: i, label: `${bm}×${bn}` }))
const WARP_OPTIONS = TRITON_WARPS.map((w) => ({ value: w, label: String(w) }))

const n = ref<number>(BIG)
const kernel = ref<'tiled' | 'double_buf'>('tiled')
const t = ref(1)
// Triton 版默认同 Notebook 动手第二段的第一种：32 × 32，1 个 wave
const blockIndex = ref(TRITON_BLOCKS.findIndex(([bm, bn]) => bm === 32 && bn === 32))
const warps = ref(1)

const choice = computed<Choice>(() => {
  if (props.route === 'hip') return hipChoiceOf(kernel.value, t.value)
  const [bm, bn] = TRITON_BLOCKS[blockIndex.value]
  return tritonChoiceOf(bm, bn, warps.value)
})
const v = computed(() => judge(choice.value, n.value))
const best = computed(() => bestOf(props.route, n.value))

const plan = computed(() => choice.value.plan)
const mark = (ok: boolean) => (ok ? '✓' : '✗')

const reuseText = computed(() => {
  const { BM, BN, BK } = plan.value
  return `块 ${BM} × ${BN}，$K$ 一圈走 ${BK}：读进来的 $A$ 的每个数用 ${BN} 次、$B$ 的用 ${BM} 次。一共读 ${bytesText(v.value.read)}，`
    + `是最少的 ${numText(v.value.read / v.value.minRead)} 倍；一共 ${v.value.groups.toLocaleString('en-US')} 组。`
})

const ldsText = computed(() => {
  const { ldsPlan, lds, pass } = v.value
  const copies = plan.value.buffers > 1 ? `（${plan.value.buffers} 份）` : ''
  const built = choice.value.built ? `，编出来 ${kibText(lds)}` : '（没编，按账上的算）'
  if (!pass.lds) return `账上 $A$、$B$ 各一块${copies} ${kibText(ldsPlan)}${built}：超过一组最多的 ${kibText(LDS_PER_GROUP)}，启动不了。`
  const fit = Math.floor(LDS_PER_WGP / (Math.ceil(lds / 1024) * 1024))
  return `账上 $A$、$B$ 各一块${copies} ${kibText(ldsPlan)}${built}。一组最多 ${kibText(LDS_PER_GROUP)}，放得下；`
    + `一个 WGP 的 ${kibText(LDS_PER_WGP)} 按 LDS 住得下 ${fit} 组。`
})

const regsText = computed(() => {
  const { perThread, vgpr, scratch } = v.value
  const head = `每个线程算 ${numText(perThread)} 个数，光累加就占 ${numText(perThread)} 个 VGPR。`
  if (vgpr === null) return `${head}一个 wave 最多 ${MAX_VGPRS} 个（ISA 3.3.2.1 节）：一定放不下。样例里没编这一种。`
  if (scratch) return `${head}编出来用了 ${vgpr} 个，还有 ${scratch} 字节存进了 scratch：溢出了。`
  return `${head}编出来用了 ${vgpr} 个，没有 scratch：放得下。`
})

const wavesLine = computed(() => {
  const { resident, limiter, work, live, wavesPerGroup, groups } = v.value
  const workText = `活够分的：$${texNumber(groups)} \\text{ 组} \\times ${wavesPerGroup} \\text{ 个 wave} / ${SIMDS} \\text{ 条 SIMD} = ${wavesText(work)}$ 个`
  if (resident === null || live === null) return `前两笔账没过，算不了。${workText}。`
  const names = limiter.map((k) => LIMITER_NAMES[k]).join('、')
  return `资源让一条 SIMD 住 ${wavesText(resident)} 个（卡在 ${names}，${OCC_CODE} 的算法）；${workText}。两样取小的：平均住 ${wavesText(live)} 个。`
})

const fix = computed(() => {
  const r = v.value
  if (!r.pass.lds) return `启动不了：一组要 ${kibText(r.lds)} LDS，超过 ${kibText(LDS_PER_GROUP)}（ISA 2.3 节）。块小一点，或者少放一份。`
  if (!r.pass.regs) {
    const maxWarps = TRITON_WARPS[TRITON_WARPS.length - 1]
    const how = props.route === 'hip'
      ? '把 $T$ 改小，每个线程少算几个数。'
      : warps.value < maxWarps
        ? '多派几个 wave（num_warps 改大），每个线程分到的就少；或者块小一点。'
        : `num_warps 已经是 ${maxWarps}：块小一点，每个线程分到的就少。`
    return `寄存器放不下：每个线程要算 ${numText(r.perThread)} 个数，溢出的值存进 scratch，用时再从显存那一层读回来（${OCC_CODE}）。${how}`
  }
  if (r.live !== null && r.resident !== null && r.work < r.resident) {
    return `住得不够：一共只有 ${r.groups} 组，平均每条 SIMD 只分到 ${wavesText(r.work)} 个 wave，不到 ${WAVE_MIN} 个。矩阵小，块就得小一点，组才多。`
  }
  const what = r.limiter.includes('lds') ? 'LDS 少放一份，一个 WGP 就多住几组。' : '每个线程少用几个 VGPR，一条 SIMD 就多住几个。'
  return `住得不够：资源只让一条 SIMD 住 ${wavesText(r.resident ?? 0)} 个 wave，不到 ${WAVE_MIN} 个。${what}`
})

const verdict = computed(() => {
  const r = v.value
  if (!r.ok) return { ok: false, text: fix.value }
  const top = best.value.intensity
  if (r.intensity === top) {
    const others = best.value.choices.filter((c) => c.id !== choice.value.id).map((c) => c.label)
    const tail = others.length ? `一样高的还有 ${others.join('、')}。` : ''
    return { ok: true, text: `三笔账都过了，复用 ${numText(r.intensity)} FLOP/字节：$${n.value}^3$ 上过关的里面，它最高。${tail}` }
  }
  return { ok: true, text: `三笔账都过了，复用 ${numText(r.intensity)} FLOP/字节。$${n.value}^3$ 上过关的最高能到 ${numText(top)}：块再大一点试试。` }
})

function showBest() {
  const top = best.value.choices[0]
  if (!top) return
  if (props.route === 'hip') {
    kernel.value = top.kernel ?? 'tiled'
    t.value = top.T ?? 1
  } else {
    blockIndex.value = TRITON_BLOCKS.findIndex(([bm, bn]) => bm === top.plan.BM && bn === top.plan.BN)
    warps.value = top.warps ?? 1
  }
}

const setup = computed(() => (props.route === 'hip'
  ? `Notebook 里的 \`tiled\`、\`double_buf\`：每组 ${HIP_BLOCK} 个线程排成 16 × 16，每个线程算 $T \\times T$ 个数，块是 $16T \\times 16T$，$K$ 一圈走 16。`
  : `Notebook 动手第二段的 \`matmul_kernel\`：$K$ 一圈走 ${TRITON_BK}，\`num_stages = 1\`；一个 program 是一组，\`num_warps\` 个 wave。`))
</script>

<template>
  <section class="tg" :aria-labelledby="titleId">
    <header class="tg__head">
      <span class="tg__eyebrow" aria-hidden="true">GAME</span>
      <strong :id="titleId" class="tg__title">tile 选择游戏</strong>
      <span class="tg__tag">规则示意 · 寄存器是参考机器上编的</span>
    </header>
    <p class="tg__rules">委托：给 <RichText :text="`$${n}^3$`" /> 的 FP32 矩阵乘挑一种分块。三笔账都要过，过了的里面，复用越高越好。<RichText :text="setup" /></p>

    <div class="tg__knobs">
      <Knob label="矩阵多大 $M = N = K$" :options="SIZE_OPTIONS" v-model="n" />
      <template v-if="route === 'hip'">
        <Knob label="写法（LDS 几份）" :options="KERNEL_OPTIONS" v-model="kernel" />
        <Knob label="每个线程算 $T \times T$ 个" :options="T_OPTIONS" v-model="t" />
      </template>
      <template v-else>
        <Knob label="块 $\mathrm{BM} \times \mathrm{BN}$" :options="BLOCK_OPTIONS" v-model="blockIndex" />
        <Knob label="一组几个 wave" code="num_warps" :options="WARP_OPTIONS" v-model="warps" />
      </template>
    </div>

    <ol class="tg__rows">
      <li class="tg__row is-score">
        <div class="tg__row-head">
          <strong>复用</strong>
          <span class="tg__num">{{ numText(v.intensity) }} FLOP/字节</span>
        </div>
        <p class="tg__why"><RichText :text="reuseText" /></p>
      </li>
      <li class="tg__row" :class="v.pass.lds ? 'is-pass' : 'is-fail'">
        <div class="tg__row-head">
          <strong><span class="tg__mark">{{ mark(v.pass.lds) }}</span> LDS 放得下</strong>
          <span class="tg__num">{{ kibText(v.lds) }}</span>
        </div>
        <p class="tg__why"><RichText :text="ldsText" /></p>
      </li>
      <li class="tg__row" :class="v.pass.regs ? 'is-pass' : 'is-fail'">
        <div class="tg__row-head">
          <strong><span class="tg__mark">{{ mark(v.pass.regs) }}</span> 寄存器放得下</strong>
          <span class="tg__num">{{ v.vgpr === null ? '—' : `${v.vgpr} 个` }}</span>
        </div>
        <p class="tg__why"><RichText :text="regsText" /></p>
      </li>
      <li class="tg__row" :class="v.pass.waves ? 'is-pass' : 'is-fail'">
        <div class="tg__row-head">
          <strong><span class="tg__mark">{{ mark(v.pass.waves) }}</span> 住得够：一条 SIMD 平均 ≥ {{ WAVE_MIN }} 个 wave</strong>
          <span class="tg__num">{{ v.live === null ? '—' : `${wavesText(v.live)} 个` }}</span>
        </div>
        <p class="tg__why"><RichText :text="wavesLine" /></p>
      </li>
    </ol>

    <p class="tg__readout" :class="verdict.ok ? 'is-pass' : 'is-fail'" aria-live="polite">
      <span class="tg__mark">{{ mark(verdict.ok) }}</span> <RichText :text="verdict.text" />
    </p>
    <div class="tg__actions">
      <button type="button" class="tg__btn" @click="showBest">看 <RichText :text="`$${n}^3$`" /> 上最好的</button>
    </div>
    <p class="tg__note">规则是示意：LDS 一组最多 {{ kibText(LDS_PER_GROUP) }} 出自 ISA 2.3 节；VGPR、scratch、编出来的 LDS 取参考机器上编的 {{ ARCH }} 样例；「平均至少 {{ WAVE_MIN }} 个 wave」和「组平均分到每条 SIMD」是这里定的简化，不是手册里的规定。哪种真的最快，要在卡上量。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4、3-6 的场景；过关的行左边一道强调色，没过的一道错误色，另有 ✓ / ✗，不只靠颜色。 */
.tg {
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

.tg__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tg__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tg__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tg__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tg__rules,
.tg__why,
.tg__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.tg__note {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tg__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

.tg__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tg__row {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tg__row.is-pass {
  box-shadow: inset 3px 0 0 var(--hg-accent);
}

.tg__row.is-fail {
  border-color: var(--hg-error);
  box-shadow: inset 3px 0 0 var(--hg-error);
}

.tg__row.is-score {
  box-shadow: inset 3px 0 0 var(--hg-group-1);
}

.tg__row-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tg__num {
  margin-left: auto;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

.tg__row.is-fail .tg__mark,
.tg__readout.is-fail .tg__mark {
  color: var(--hg-error-ink);
}

.tg__row.is-pass .tg__mark,
.tg__readout.is-pass .tg__mark {
  color: var(--hg-accent-ink);
}

.tg__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.tg__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.tg__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  cursor: pointer;
}

.tg__btn:hover {
  border-color: var(--hg-accent);
}

.tg__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}
</style>
