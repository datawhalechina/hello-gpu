<script setup lang="ts">
/**
 * 3-8 探索三「从一块到整个矩阵」末尾：账和实测并排，和 rocBLAS、hipBLASLt 比（关卡自己的 scenes，不用登记组件）。
 *
 * 每种写法一行：Notebook 里的名字，一个 wave 每走 16 个 K 读几份 A、B、做几条 WMMA、每份用几次，块的算术强度（同
 * hg.tiles(dtype=torch.float16)），编译样例（参考机器上编的）里的 VGPR；右边是实测的算力，横条按 RX 9070 XT 产品页的 FP16
 * 矩阵峰值画满，竖线是 2-4 实测的 FP32 FMA 峰值。最上面两行是 2-4 参考记录里 4096³ 的 torch.mm（FP16、FP32 各一次）。
 * 下面几行默认是这一关的参考记录（matrix.ts 的 HERE）：Notebook 动手第三段那张 hg.compare 表。读者可以把自己的表贴进来
 * （matrix.ts 的 parseCompareTable），只在这一页的内存里，不存、不上传。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { HARDWARE_DEVICES, formatParam } from '@course/hardware.ts'
import { stageById } from '@course/outline.ts'
import {
  HANDS_ON, HERE, KERNELS, LIBRARIES, MM16, ROOF, TableError, accountOf, numText, parseCompareTable, type Route,
} from '../matrix.ts'

const props = defineProps<{ route: Route }>()

const uid = useId()
const titleId = `${uid}-title`
const pasteId = `${uid}-paste`

const ROOF_CODE = stageById('forge-roofline').code
const ROOF_HREF = withBase(archiveHref(ROOF.entry))
const PEAK = HARDWARE_DEVICES['rx-9070-xt'].params.peakFp16Matrix
const PEAK_TFLOPS = PEAK.value as number
const routeName = computed(() => (props.route === 'hip' ? 'HIP' : 'Triton'))
const hereHref = computed(() => withBase(archiveHref(HERE[props.route].entry)))

/** hg.compare 表里的一行：名字、中位数（ms）、算力（TFLOPS）。 */
interface Timed {
  name: string
  ms: number
  tflops: number
}

interface Row {
  key: string
  name: string
  note: string
  tflops: number
  /** 2-4 参考记录里的真实测量（不是这张表里的）。 */
  reference: boolean
}

const accounts = computed(() => KERNELS[props.route].map((k) => accountOf(k)))

const isLibrary = (name: string) => (LIBRARIES as readonly string[]).includes(name)

function noteOf(name: string): string {
  if (isLibrary(name)) return 'PyTorch 调的库：分块、读法都由库自己挑（hg.blas 换的）'
  const found = accounts.value.find((a) => a.kernel.name === name)
  if (!found) return ''
  const { kernel: k, aFrags, bFrags, wmmas, aUses, bUses, intensity } = found
  const reuse = wmmas === 1 ? '每份只用 1 次' : `$A$ 每份用 ${aUses} 次、$B$ 每份用 ${bUses} 次`
  return `一组 ${k.BM} × ${k.BN}、${k.waves} 个 wave；一个 wave 每走 16 个 $K$ 读 $A$ ${aFrags} 份、$B$ ${bFrags} 份，做 ${wmmas} 条 WMMA，${reuse}`
    + `${k.viaLds === null ? '（读法由编译器排）' : k.viaLds ? '（经过 LDS）' : '（直接读显存）'}；算术强度 ${numText(intensity)} FLOP/字节；VGPR ${k.built.vgpr} 个`
}

const REFERENCE: Row[] = [
  { key: 'mm16', name: 'torch.mm（FP16，$4096^3$）', note: `${ROOF_CODE} 关参考记录（AMD Radeon RX 9070 XT）的练习 3：矩阵比 Notebook 这一段大`, tflops: MM16.tflops, reference: true },
  { key: 'mm32', name: 'torch.mm（FP32，$4096^3$）', note: '同一条记录：FP32 走不了 WMMA', tflops: ROOF.mm.tflops, reference: true },
]

const pasted = ref('')
const mine = ref<Timed[] | null>(null)
const problem = ref<{ symptom: string; reason: string; fix: string } | null>(null)

/** 画哪张表：读者贴的，或者这一关的参考记录（名字同 Notebook 里交给 hg.compare 的）。 */
const table = computed<Timed[]>(() => mine.value
  ?? Object.entries(HERE[props.route].blas).map(([name, r]) => ({ name, ms: r.ms, tflops: r.tflops })))

const scale = computed(() => Math.max(PEAK_TFLOPS, ...table.value.map((r) => r.tflops)))
const fmaLeft = computed(() => `${(ROOF.tflops / scale.value) * 100}%`)

const rows = computed(() => [
  ...REFERENCE,
  ...table.value.map((r) => ({ key: r.name, name: r.name, note: noteOf(r.name), tflops: r.tflops, reference: false })),
].map((r) => ({
  ...r,
  width: `${Math.min(100, (r.tflops / scale.value) * 100)}%`,
  text: `${numText(r.tflops)} TFLOPS`,
})))

const fastest = (list: Timed[]) => list.reduce((a, b) => (b.tflops > a.tflops ? b : a))

const readout = computed(() => {
  const lead = mine.value ? '' : `参考机器上（这一关的参考记录，${routeName.value} 版）：`
  const libs = LIBRARIES.flatMap((name) => table.value.filter((r) => r.name === name))
  const own = table.value.filter((r) => !isLibrary(r.name))
  if (!libs.length || !own.length) {
    const best = fastest(table.value)
    return `最快的是 ${best.name}（${numText(best.tflops)} TFLOPS）。表里要同时有库（rocBLAS、hipBLASLt）和自己的写法，才比得出你的写法到了库的几成。`
  }
  const lib = fastest(libs)
  const best = fastest(own)
  const pair = libs.length === 2
    ? `${libs[0].name} ${numText(libs[0].tflops)}、${libs[1].name} ${numText(libs[1].tflops)} TFLOPS；`
    : ''
  return `${lead}${pair}${mine.value ? '你的写法' : '几种写法'}里最快的是 ${best.name}，${numText(best.tflops)} TFLOPS，是 ${lib.name} 的 ${Math.round((best.tflops / lib.tflops) * 100)}%。`
})

function load() {
  try {
    // 表头里有「算力 TFLOPS」时每一行都有算力，没有时每一行都没有（parseCompareTable）
    const timed = parseCompareTable(pasted.value).flatMap((r) => (r.tflops === null ? [] : [{ name: r.name, ms: r.ms, tflops: r.tflops }]))
    if (!timed.length) {
      throw new TableError('表里没有「算力 TFLOPS」这一列。', 'hg.compare 只有在传了 flops 时才算算力。',
        `贴 Notebook 动手第三段 board = hg.compare(…, flops=2 * n**3) 打印的那张表（n = ${HANDS_ON}）。`)
    }
    mine.value = timed
    problem.value = null
  } catch (error) {
    problem.value = error instanceof TableError
      ? { symptom: error.message, reason: error.reason, fix: error.fix }
      : { symptom: '读不了这份数据。', reason: `${(error as Error).message}。`, fix: '照原样复制 hg.compare 打印的整张表，再试一次。' }
  }
}

function reset() {
  mine.value = null
  problem.value = null
}
</script>

<template>
  <section class="bb" :aria-labelledby="titleId">
    <header class="bb__head">
      <span class="bb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bb__title">账和实测并排：和 rocBLAS、hipBLASLt 比</strong>
      <span class="bb__tag">{{ mine ? '你的实测' : '账是算的 · 参考机器上测的' }}</span>
    </header>
    <p class="bb__rules">
      FP16 的 {{ HANDS_ON }} × {{ HANDS_ON }} 乘 {{ HANDS_ON }} × {{ HANDS_ON }}（Notebook 动手第三段）。每种写法一行：上面是账，下面是实测的算力。横条按 RX 9070 XT 的 FP16 矩阵峰值 {{ formatParam(PEAK) }}（产品页）画满，竖线是 {{ ROOF_CODE }} 关实测的 FP32 FMA 峰值 {{ ROOF.tflops }} TFLOPS。
    </p>

    <ul class="bb__rows" :aria-label="mine ? '你贴的表，每种写法一行' : '每种写法一行'">
      <li v-for="r in rows" :key="r.key" class="bb__row" :class="{ 'is-reference': r.reference }">
        <strong class="bb__name"><RichText :text="r.name" /></strong>
        <span v-if="r.note" class="bb__note"><RichText :text="r.note" /></span>
        <div class="bb__line">
          <span class="bb__track" aria-hidden="true">
            <span class="bb__fill" :style="{ width: r.width }" />
            <span class="bb__fma" :style="{ left: fmaLeft }" />
          </span>
          <span class="bb__num">{{ r.text }}</span>
        </div>
      </li>
    </ul>

    <p class="bb__readout" aria-live="polite">{{ readout }}</p>
    <p class="bb__note">
      最上面两行出自 {{ ROOF_CODE }} 关的<a :href="ROOF_HREF">参考记录</a>；其余各行<template v-if="mine">是你贴的表</template><template v-else>出自这一关的<a :href="hereHref">参考记录</a>（{{ routeName }} 版）</template>。VGPR 出自参考机器上编的样例。
    </p>

    <details class="bb__mine">
      <summary>换成你自己卡上的数据</summary>
      <p class="bb__how">{{ routeName }} 版 Notebook 动手第三段 board = hg.compare({"rocBLAS": …, "hipBLASLt": …, **rounds.timings}, …) 打印的表：把一整张表（从「中位数 ms」那一行起）复制到下面。只在这一页里读，不存、不上传。</p>
      <label :for="pasteId" class="bb__paste-label">hg.compare 打印的表</label>
      <textarea :id="pasteId" v-model="pasted" class="bb__paste" rows="5" spellcheck="false" />
      <div class="bb__actions">
        <button type="button" class="bb__btn" :disabled="!pasted.trim()" @click="load">读这份</button>
        <button v-if="mine" type="button" class="bb__btn" @click="reset">换回参考记录</button>
      </div>
      <p v-if="problem" class="bb__error" role="alert">
        <strong>{{ problem.symptom }}</strong>{{ problem.reason }}{{ problem.fix }}
      </p>
    </details>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-4 到 3-7 的场景；贴数据的那一块同 3-5 的 BankBench、3-6 的 RoundsBench。 */
.bb {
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

.bb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bb__rules,
.bb__how,
.bb__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.bb__rows {
  display: flex;
  flex-direction: column;
  gap: 10px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bb__row {
  display: flex;
  flex-direction: column;
  gap: 3px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.bb__row.is-reference {
  border-style: dashed;
}

.bb__name {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.bb__row .bb__note {
  font-size: 13px;
  overflow-wrap: anywhere;
}

.bb__line {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 8em;
  align-items: center;
  gap: 8px;
  font-size: 13px;
}

.bb__track {
  position: relative;
  height: 10px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
}

.bb__fill {
  display: block;
  height: 100%;
  min-width: 3px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-sky-ink);
}

.bb__row.is-reference .bb__fill {
  background: var(--hg-ink-2);
}

.bb__fma {
  position: absolute;
  top: -3px;
  bottom: -3px;
  width: 2px;
  background: var(--hg-amber-ink);
}

.bb__num {
  font-family: var(--hg-font-mono);
  font-size: 12px;
  text-align: right;
}

.bb__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.bb__mine summary {
  cursor: pointer;
  font-size: 14px;
  font-weight: 600;
}

.bb__mine summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.bb__mine[open] {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.bb__paste-label {
  font-size: 13px;
  font-weight: 600;
}

.bb__paste {
  width: 100%;
  box-sizing: border-box;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  resize: vertical;
}

.bb__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.bb__btn {
  padding: 6px 14px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 14px;
  cursor: pointer;
}

.bb__btn:disabled {
  cursor: not-allowed;
  opacity: 0.5;
}

.bb__btn:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.bb__error {
  margin: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 14px;
  line-height: 1.6;
}
</style>
