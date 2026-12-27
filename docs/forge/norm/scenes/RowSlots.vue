<script setup lang="ts">
/**
 * 2-10 探索三「整行留在寄存器里」（关卡自己的 scenes，不用登记组件）：一组的寄存器位置装不装得下一行。
 * route 定哪条路线，放在对应的 RouteBlock 里（同 2-9 的 RowTeam）。
 * HIP：每个线程 float v[16]，第 k 个位置是第 t + k · block 列（同 rms_one 的循环）。旋钮选一行多少个数和 block；
 * 画线程 0 和最后一个线程的 16 个位置，有数的实心、空位（填 0）空心带斜线；再画一组的位置和这一行的长短，装不下的列标出来。
 * Triton：BLOCK 取不小于列数的 2 的幂，mask 掉的位置填 0；一个 program 的 num_warps × wave 个线程平分 BLOCK 个数。
 * 旋钮选一行多少个数和 num_warps，写每个线程拿几个、一个线程最多几个 VGPR。数在 norm.ts（hipSlots、tritonSlots）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import type { Route } from '../../route-advanced/launch.ts'
import {
  MAX_VGPRS, SLOTS, SLOT_BLOCKS, SLOT_COLS, SLOT_COLS_DEFAULT, SLOT_WARPS, hipSlots, hipThreadSlots, tritonSlots,
} from '../norm.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const hip = computed(() => props.route === 'hip')

const COL_OPTIONS = SLOT_COLS.map((c) => ({ value: c, label: String(c) }))
const cols = ref<number>(SLOT_COLS_DEFAULT)
// 默认是 Notebook 的配置：HIP 一组 256 个线程，Triton num_warps = 4。
const block = ref<number>(SLOT_BLOCKS[0])
const warps = ref<number>(SLOT_WARPS[0])

const hipView = computed(() => hipSlots(cols.value, block.value))
const tritonView = computed(() => tritonSlots(cols.value, warps.value))

/** 画哪两个线程：线程 0 和组里最后一个。 */
const threads = computed(() => [0, block.value - 1].map((t) => {
  const slots = hipThreadSlots(t, cols.value, block.value)
  const used = slots.filter((c): c is number => c !== null)
  const list = used.length <= 4 ? used.join('、') : `${used[0]}、${used[1]}、……、${used[used.length - 1]}`
  return { t, slots, text: used.length ? `用上 ${used.length} 个：第 ${list} 列` : '一个也没用上' }
}))

/** 一组的位置和这一行谁长：横条按长的那个定满格。 */
const hipBar = computed(() => {
  const v = hipView.value
  const whole = Math.max(v.capacity, v.cols)
  return {
    filled: `${((Math.min(v.cols, v.capacity) / whole) * 100).toFixed(2)}%`,
    empty: `${((v.empty / whole) * 100).toFixed(2)}%`,
    missed: `${((v.missed / whole) * 100).toFixed(2)}%`,
  }
})

const tritonBar = computed(() => {
  const v = tritonView.value
  return { filled: `${((v.cols / v.block) * 100).toFixed(2)}%`, empty: `${((v.empty / v.block) * 100).toFixed(2)}%` }
})

const readout = computed(() => {
  if (hip.value) {
    const v = hipView.value
    if (!v.fits) {
      return `一行 ${v.cols} 个数，一组 ${v.block} 个线程只有 ${v.capacity} 个位置。循环只走 ${SLOTS} 步，第 ${v.capacity} 列以后 ${v.missed} 个数没人读，`
        + '也没人写：平方和少了一截，前面的结果也跟着错。kernel 不报错，要靠校验查出来。'
    }
    if (!v.empty) return `一行 ${v.cols} 个数，一组 ${v.block} 个线程，每个线程正好用满 ${SLOTS} 个位置：整行都在寄存器里，没有空位。`
    return `一行 ${v.cols} 个数，一组 ${v.block} 个线程：每个线程最多用上 ${v.perThread} 个位置，一组 ${v.capacity} 个位置里 ${v.empty} 个是空位，`
      + '填 0。0 加进和、平方和都不改变结果，RMSNorm 照样对。用不上的位置也占着寄存器：可以把 16 改小再编译。'
  }
  const v = tritonView.value
  const pad = v.empty ? `后 ${v.empty} 个位置 mask 掉，填 0` : '没有空位'
  if (!v.fits) {
    return `BLOCK = ${v.block}，每个线程要拿 ${v.perThread} 个数，一个线程最多只有 ${MAX_VGPRS} 个 VGPR：装不下。行这么长只能读两遍，见 Notebook 的练习 2。`
  }
  return `BLOCK 取 ${v.block}（不小于 ${v.cols} 的 2 的幂），${pad}。一个 program ${v.threads} 个线程（${v.numWarps} × ${v.wave}），每个线程拿 ${v.perThread} 个数，`
    + `至少占 ${v.perThread} 个 VGPR。`
})
</script>

<template>
  <section class="rs" :aria-labelledby="titleId">
    <header class="rs__head">
      <span class="rs__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rs__title">{{ hip ? '一组的寄存器位置：float v[16]' : '一个 program 装一行：BLOCK' }}</strong>
      <span class="rs__tag">按代码数</span>
    </header>
    <p v-if="hip" class="rs__rules">
      <RichText text="每个线程 16 个位置，第 $k$ 个位置放第 $t + k \times \mathrm{block}$ 列，一组一共 $16 \times \mathrm{block}$ 个位置。没有数的位置填 0。" />
    </p>
    <p v-else class="rs__rules">
      BLOCK 取不小于列数的 2 的幂，整行一次读进来；多出来的位置用 mask 填 0。一个 program 的线程平分这 BLOCK 个数（wave 32 的卡）。
    </p>

    <div class="rs__knobs">
      <Knob label="一行多少个数" code="cols" :options="COL_OPTIONS" v-model="cols" />
      <Knob v-if="hip" label="一组多少线程" code="block" :options="SLOT_BLOCKS" v-model="block" />
      <Knob v-else label="几个 wave" code="num_warps" :options="SLOT_WARPS" v-model="warps" />
    </div>

    <template v-if="hip">
      <div v-for="thread in threads" :key="thread.t" class="rs__thread">
        <span class="rs__who">线程 {{ thread.t }}</span>
        <span class="rs__slots" aria-hidden="true">
          <i v-for="(c, k) in thread.slots" :key="k" class="rs__slot" :class="c === null ? 'is-empty' : 'is-used'" />
        </span>
        <span class="rs__text">{{ thread.text }}</span>
      </div>

      <div class="rs__bar-row">
        <span class="rs__bar-name">一组的位置和这一行</span>
        <span class="rs__track" aria-hidden="true">
          <span class="rs__fill is-used" :style="{ width: hipBar.filled }" />
          <span class="rs__fill is-empty" :style="{ width: hipBar.empty }" />
          <span class="rs__fill is-missed" :style="{ width: hipBar.missed }" />
        </span>
      </div>

      <dl class="rs__sums">
        <div><dt>一组的位置</dt><dd>{{ hipView.capacity }} 个</dd></div>
        <div><dt>每个线程用上</dt><dd>{{ hipView.perThread }} / {{ SLOTS }}</dd></div>
        <div><dt>空位（填 0）</dt><dd>{{ hipView.empty }} 个</dd></div>
        <div><dt>装不下的列</dt><dd :class="{ 'is-wrong': hipView.missed > 0 }">{{ hipView.missed }} 个</dd></div>
      </dl>
    </template>

    <template v-else>
      <div class="rs__bar-row">
        <span class="rs__bar-name">BLOCK 个位置</span>
        <span class="rs__track" aria-hidden="true">
          <span class="rs__fill is-used" :style="{ width: tritonBar.filled }" />
          <span class="rs__fill is-empty" :style="{ width: tritonBar.empty }" />
        </span>
      </div>

      <dl class="rs__sums">
        <div><dt>BLOCK</dt><dd>{{ tritonView.block }}</dd></div>
        <div><dt>一个 program 的线程</dt><dd>{{ tritonView.threads }} 个</dd></div>
        <div><dt>每个线程拿</dt><dd :class="{ 'is-wrong': !tritonView.fits }">{{ tritonView.perThread }} 个</dd></div>
        <div><dt>空位（填 0）</dt><dd>{{ tritonView.empty }} 个</dd></div>
      </dl>
    </template>

    <p class="rs__readout" aria-live="polite">{{ readout }}</p>
    <p class="rs__verdict">
      整行留在寄存器里，要{{ hip ? '一组的位置' : '每个线程的寄存器' }}装得下一行。空位填 0，求和、平方和不受影响；先减均值以后，空位就不是 0 了，挑战里要处理它。
    </p>
    <p class="rs__note">
      实心是有数的位置，空心带斜线是空位{{ hip ? '，红色斜线是装不下、没人读的列' : '' }}。{{ hip ? '只画了两个线程，别的线程的空位在同样几个位置。' : 'Triton 怎样把数分给线程由编译器定，这里按平均分算。' }}一个线程最多 {{ MAX_VGPRS }} 个 VGPR（RDNA 4 的指令集手册），装一行的数之外还有别的变量要放。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 到 2-9 的场景。 */
.rs {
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

.rs__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rs__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rs__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rs__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rs__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.rs__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 一个线程的 16 个位置 ---------- */

.rs__thread {
  display: grid;
  grid-template-columns: 5.5em auto minmax(0, 1fr);
  align-items: center;
  gap: 4px 12px;
}

.rs__who {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.rs__slots {
  display: grid;
  grid-template-columns: repeat(16, 12px);
  gap: 3px;
}

.rs__slot {
  display: block;
  width: 12px;
  height: 12px;
  border: 2px solid var(--hg-accent-ink);
  border-radius: 2px;
}

.rs__slot.is-used {
  background: var(--hg-accent-ink);
}

/* 空位：空心再加斜线，不只靠颜色（01 第 7 节）。 */
.rs__slot.is-empty {
  border-color: var(--hg-border-strong);
  background: repeating-linear-gradient(45deg, var(--hg-surface) 0 2px, var(--hg-border-strong) 2px 3px);
}

.rs__text {
  color: var(--hg-ink-2);
  font-size: 13px;
  overflow-wrap: anywhere;
}

/* ---------- 横条：一组的位置和这一行 ---------- */

.rs__bar-row {
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 6px 12px;
}

.rs__bar-name {
  color: var(--hg-ink-2);
  font-size: 13px;
  white-space: nowrap;
}

.rs__track {
  display: flex;
  height: 14px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.rs__fill {
  display: block;
  flex: none;
  height: 100%;
}

.rs__fill.is-used {
  background: var(--hg-accent);
}

.rs__fill.is-empty {
  background: repeating-linear-gradient(45deg, var(--hg-surface) 0 3px, var(--hg-border-strong) 3px 5px);
}

.rs__fill.is-missed {
  background: repeating-linear-gradient(45deg, var(--hg-error-ink) 0 4px, var(--hg-surface) 4px 8px);
}

.rs__sums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 6px;
  margin: 0;
}

.rs__sums div {
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.rs__sums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.rs__sums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

.rs__sums dd.is-wrong {
  color: var(--hg-error-ink);
}

.rs__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.rs__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.rs__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .rs {
    padding: 16px;
  }

  .rs__thread {
    grid-template-columns: 1fr;
  }

  .rs__slots {
    grid-template-columns: repeat(16, 11px);
  }

  .rs__slot {
    width: 11px;
    height: 11px;
  }

  .rs__bar-row {
    grid-template-columns: 1fr;
  }
}
</style>
