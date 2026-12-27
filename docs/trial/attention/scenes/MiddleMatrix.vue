<script setup lang="ts">
/**
 * 3-9 探索二「中间矩阵：照公式算要搬多少」（关卡自己的 scenes，不用登记组件）。
 *
 * 两个旋钮：N = L（一个 head 有几个 query、几个 key）和 head 数，d 固定 64、FP16（同 Notebook）。左边是 naive 经过的四个算子，
 * 右边是融合成一个 kernel 的写法，每个算子的读写按 hg.traffic 分四类记账（attention.ts 的 naiveOps、fusedOps）；下面是一共搬、
 * 其中中间结果、最少要搬，两根横条按 naive 的一共定长短。最后一段是推算的下限：搬数据按 2-4 参考记录的峰值带宽，两次矩阵乘
 * 按同一条记录里 FP16 torch.mm 的算力；再写一个中间矩阵占 RX 9070 XT 显存的几成。都是算出来的，不是量出来的。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  HANDS_ON, HEAD_CHOICES, LENGTHS, MM16, ROOF, TRAFFIC_KINDS, VRAM_GB, keyBytes, leastBytes, msText, queryBytes, timesText,
  trafficBytes, trafficOf, type OpBytes, type Shape,
} from '../attention.ts'

const uid = useId()
const titleId = `${uid}-title`

const length = ref<number>(HANDS_ON.N)
const heads = ref<number>(HANDS_ON.heads)
const LENGTH_OPTIONS = LENGTHS.map((n) => ({ value: n, label: String(n) }))
const HEAD_OPTIONS = HEAD_CHOICES.map((h) => ({ value: h, label: String(h) }))

const shape = computed<Shape>(() => ({ heads: heads.value, N: length.value, L: length.value, d: HANDS_ON.d }))
const account = computed(() => trafficOf(shape.value))
const least = computed(() => leastBytes(shape.value))

/** 一个算子的读写写成一句：「读输入 16.8 MB · 写中间结果 537 MB」，没有的类不写。 */
function amountsOf(row: OpBytes): string {
  return TRAFFIC_KINDS.filter((k) => row[k.key] > 0).map((k) => `${k.label} ${trafficBytes(row[k.key])}`).join(' · ')
}

/** 横条的长短按 naive 的一共算。 */
const share = (bytes: number) => `${(bytes / account.value.naiveBytes) * 100}%`

const sides = computed(() => [
  { key: 'naive', title: '照公式算：naive', code: 'torch.softmax(q @ k.mT / math.sqrt(d), dim=-1) @ v', ops: account.value.naive },
  { key: 'fused', title: '融合成一个 kernel', code: 'row、分块、SDPA 的融合后端', ops: account.value.fused },
])

const readout = computed(() => {
  const a = account.value
  const s = shape.value
  const ratio = timesText(a.naiveBytes / a.fusedBytes)
  const both = 2 * a.matrix / 1e9
  const fit = both > VRAM_GB
    ? `除以 $\\sqrt{d}$ 那一步，旧的 $S$ 和新算出的那份同时在显存里：两份 ${both.toFixed(1)} GB，比 RX 9070 XT 的 ${VRAM_GB} GB 显存还多，照公式算在这张卡上跑不了。`
    : `一个中间矩阵占 RX 9070 XT 显存（${VRAM_GB} GB）的 ${(a.ofVram * 100).toFixed(1)}%。`
  return `$N = L = ${s.N}$、${s.heads} 个 head：naive 一共搬 ${trafficBytes(a.naiveBytes)}，其中中间结果 ${trafficBytes(a.tempBytes)}，是融合的 ${ratio}。${fit}$N$ 翻一倍，中间矩阵变成 4 倍，最少要搬的只变成 2 倍。`
})
</script>

<template>
  <section class="mm" :aria-labelledby="titleId">
    <header class="mm__head">
      <span class="mm__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="mm__title">照公式算，要搬多少</strong>
      <span class="mm__tag">按 hg.traffic 的数法</span>
    </header>
    <p class="mm__rules">
      <RichText :text="`FP16，$d = ${HANDS_ON.d}$：$Q$、$O$ 各 ${trafficBytes(queryBytes(shape))}，$K$、$V$ 各 ${trafficBytes(keyBytes(shape))}，一个 $N \\times L$ 的中间矩阵 ${trafficBytes(account.matrix)}。`" />每个算子把它读的 Tensor 读一遍、结果写一遍，同 <code translate="no">hg.traffic</code> 分四类记账。
    </p>

    <div class="mm__knobs">
      <Knob label="一个 head 几个 query、几个 key（$N = L$）" :options="LENGTH_OPTIONS" v-model="length" />
      <Knob label="几个 head" :options="HEAD_OPTIONS" v-model="heads" />
    </div>

    <div class="mm__sides">
      <div v-for="side in sides" :key="side.key" class="mm__side" :class="`is-${side.key}`">
        <strong class="mm__side-title">{{ side.title }}</strong>
        <code class="mm__side-code" translate="no">{{ side.code }}</code>
        <ol class="mm__ops">
          <li v-for="(row, k) in side.ops" :key="k" class="mm__op">
            <span class="mm__op-name"><b translate="no">{{ row.op }}</b><code v-if="side.key === 'naive'" translate="no">{{ row.code }}</code></span>
            <span class="mm__op-bytes">{{ amountsOf(row) }}</span>
          </li>
        </ol>
      </div>
    </div>

    <dl class="mm__sums">
      <div><dt>naive 一共搬</dt><dd>{{ trafficBytes(account.naiveBytes) }}</dd></div>
      <div><dt>其中中间结果</dt><dd>{{ trafficBytes(account.tempBytes) }}</dd></div>
      <div><dt>融合以后（最少要搬）</dt><dd>{{ trafficBytes(least) }}</dd></div>
      <div><dt><RichText text="$\text{naive} / \text{融合}$" /></dt><dd>{{ timesText(account.naiveBytes / account.fusedBytes) }}</dd></div>
    </dl>

    <div class="mm__bars" aria-hidden="true">
      <span class="mm__bar-name">naive</span>
      <span class="mm__track">
        <span class="mm__fill is-least" :style="{ width: share(least) }" />
        <span class="mm__fill is-temp" :style="{ width: share(account.tempBytes) }" />
      </span>
      <span class="mm__bar-name">融合</span>
      <span class="mm__track"><span class="mm__fill is-least" :style="{ width: share(least) }" /></span>
    </div>

    <dl class="mm__times">
      <div>
        <dt>naive 光搬数据，至少</dt>
        <dd>{{ msText(account.naiveMs) }} ms</dd>
      </div>
      <div>
        <dt>融合：搬数据至少</dt>
        <dd>{{ msText(account.fusedReadMs) }} ms</dd>
      </div>
      <div>
        <dt>融合：两次矩阵乘至少</dt>
        <dd>{{ msText(account.computeMs) }} ms</dd>
      </div>
    </dl>
    <p class="mm__how">
      推算的下限：<RichText :text="`$\\text{字节} / \\text{${ROOF.gbps} GB/s}$`" />（2-4 参考记录测的峰值带宽）；浮点运算 <RichText :text="`$4NLd \\times \\text{head 数} = \\text{${(account.flops / 1e9).toFixed(1)} GFLOP}$，`" />除以 {{ MM16.tflops }} TFLOPS（同一条记录里 FP16 torch.mm 的算力），softmax 的指数不算。
    </p>

    <p class="mm__readout" aria-live="polite"><RichText :text="readout" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 的 TrafficCounter 和 3-x 的场景。 */
.mm {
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

.mm__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.mm__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.mm__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.mm__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.mm__rules,
.mm__how {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
}

.mm__how {
  font-size: 13px;
}

.mm__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.mm__sides {
  display: grid;
  grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
  gap: 12px;
}

.mm__side {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.mm__side.is-fused {
  border-color: var(--hg-accent);
}

.mm__side-title {
  font-size: 14px;
}

.mm__side-code {
  font-size: 12px;
  overflow-wrap: anywhere;
}

.mm__ops {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0 0 0 20px;
}

.mm__op {
  display: flex;
  flex-direction: column;
  gap: 1px;
  font-size: 13px;
}

.mm__op-name {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 8px;
}

.mm__op-name b {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.mm__op-name code {
  font-size: 12px;
}

.mm__op-bytes {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.mm__sums,
.mm__times {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
}

.mm__times {
  grid-template-columns: repeat(3, minmax(0, 1fr));
}

.mm__sums div,
.mm__times div {
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  padding: 8px 12px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.mm__sums dt,
.mm__times dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.mm__sums dd,
.mm__times dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 18px;
  font-weight: 700;
}

.mm__bars {
  display: grid;
  grid-template-columns: 3em minmax(0, 1fr);
  align-items: center;
  gap: 6px 10px;
  font-size: 13px;
}

.mm__track {
  display: flex;
  height: 12px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-border);
  overflow: hidden;
}

.mm__fill {
  display: block;
  height: 100%;
}

/* 最少要搬的那段很短，给它留一点宽度，看得见。 */
.mm__fill.is-least {
  min-width: 3px;
  background: var(--hg-sky-ink);
}

.mm__fill.is-temp {
  background: repeating-linear-gradient(135deg, var(--hg-error) 0 4px, var(--hg-error-soft) 4px 8px);
}

.mm__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

@media (max-width: 640px) {
  .mm {
    padding: 16px;
  }

  .mm__sides,
  .mm__sums,
  .mm__times {
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  }

  .mm__sides {
    grid-template-columns: minmax(0, 1fr);
  }

  .mm__sums dd,
  .mm__times dd {
    font-size: 16px;
  }
}
</style>
