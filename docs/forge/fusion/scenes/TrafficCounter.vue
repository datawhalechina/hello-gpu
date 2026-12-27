<script setup lang="ts">
/**
 * 2-7 探索一「数一数搬了多少」（关卡自己的 scenes，不用登记组件）：读写字节计数器。旋钮选一行代码：torch 分两步算的
 * F.gelu(x + b)、照公式一步一步写的 gelu_steps(x + b)（9 个算子），或者一个 kernel 算完的融合版 bias_gelu(x, b)；
 * 下面一个算子一行，列出它读写了什么、各算哪一类，再和「最少要搬」比。
 * 字节按算法数，同 hg.traffic（fusion.ts 的 countTraffic）：每个算子把读的 Tensor 读一遍、结果写一遍，偏置广播只算一份。
 * 不只靠颜色：读是实心块、写是空心块；中间结果另加斜线；旁边写着类别和字节数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import {
  BIAS, COUNTER_LINES, INPUTS, LINES, NOTEBOOK_SHAPE, OUTPUT, TRAFFIC_KINDS, countTraffic, ratioText, tensorBytes, trafficBytes,
  type LineName, type OpTraffic,
} from '../fusion.ts'

const titleId = `${useId()}-title`

const NAMES: Record<string, string> = {
  bias_gelu: '`F.gelu(x + b)`',
  steps: '`gelu_steps(x + b)`',
  mine: '融合：`bias_gelu(x, b)`',
}
const OPTIONS = COUNTER_LINES.map((name) => ({ value: name, label: NAMES[name] }))
const chosen = ref<LineName>('bias_gelu')

const X_BYTES = tensorBytes('x', NOTEBOOK_SHAPE)
const B_BYTES = tensorBytes(BIAS, NOTEBOOK_SHAPE)
const SHAPE = `${NOTEBOOK_SHAPE.rows}×${NOTEBOOK_SHAPE.cols}`

const traffic = computed(() => countTraffic(LINES[chosen.value]))
/** 几行里搬得最多的那一行：两条横条按它定长短，换一行时长短看得出来。 */
const MAX_TOTAL = Math.max(...COUNTER_LINES.map((name) => countTraffic(LINES[name]).total))

type BlockKind = 'input' | 'temp' | 'output'
interface Block {
  key: string
  name: string
  kind: BlockKind
  write: boolean
  /** 偏置只有一行，画成小块。 */
  small: boolean
}

function blocksOf(row: OpTraffic): Block[] {
  const reads = row.op.reads.map((name, k) => ({
    key: `r${k}${name}`,
    name,
    kind: (INPUTS.includes(name) ? 'input' : 'temp') as BlockKind,
    write: false,
    small: name === BIAS,
  }))
  const out = row.op.out
  return [...reads, { key: `w${out}`, name: out, kind: out === OUTPUT ? 'output' : 'temp', write: true, small: false }]
}

/** 一个算子的读写，按 hg.traffic 的四类写成几小段（没有的那类不写）。 */
function amountsOf(row: OpTraffic): string {
  return TRAFFIC_KINDS.filter(({ key }) => row[key] > 0).map(({ key, label }) => `${label} ${trafficBytes(row[key])}`).join(' · ')
}

function share(bytes: number): string {
  return `${((bytes / MAX_TOTAL) * 100).toFixed(2)}%`
}

/** 被读得最多的中间结果：名字和遍数。 */
const mostRead = computed(() => {
  const counts = new Map<string, number>()
  for (const op of traffic.value.line.ops) {
    for (const name of op.reads) if (!INPUTS.includes(name)) counts.set(name, (counts.get(name) ?? 0) + 1)
  }
  let best: [string, number] | null = null
  for (const entry of counts) if (!best || entry[1] > best[1]) best = entry
  return best
})

const readout = computed(() => {
  const t = traffic.value
  const total = trafficBytes(t.total)
  const least = trafficBytes(t.least)
  if (t.line.own) {
    return `融合版是你要写的 kernel：加完偏置的 \`v\` 留在寄存器里，接着算 GELU。只读 $x$、$b$，只写 $y$，一共 ${total}，正好是最少要搬的。`
      + 'hg.traffic 看不见自己写的 kernel，这一行照代码数。'
  }
  const temps = t.ops.filter((row) => row.write_temp > 0).map((row) => row.op.out)
  const most = mostRead.value
  const story = temps.length === 1
    ? `中间结果 ${temps[0]} 写回显存一遍，下一步再把它读回来`
    : `${temps.length} 个中间结果各写回显存一遍${most && most[1] > 1 ? `，${most[0]} 被后面 ${most[1]} 步各读一遍` : ''}`
  return `\`${t.line.code}\` 是 ${t.ops.length} 个算子：${story}。中间结果进出一共 ${trafficBytes(t.temp)}；`
    + `这一行一共 ${total}，是最少要搬（${least}）的 ${ratioText(t.ratio)} 倍。`
})
</script>

<template>
  <section class="tc" :aria-labelledby="titleId">
    <header class="tc__head">
      <span class="tc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="tc__title">读写字节计数器</strong>
      <span class="tc__tag">按算法数</span>
    </header>
    <p class="tc__rules">
      <RichText text="$x$" /> 是 {{ SHAPE }} 的 FP32（{{ trafficBytes(X_BYTES) }}），偏置 <RichText text="$b$" /> 每列一个数（{{ trafficBytes(B_BYTES) }}）。每个算子把它读的 Tensor 读一遍、把结果写一遍，和 <code translate="no">hg.traffic</code> 一样，分四类记账。
    </p>

    <div class="tc__knobs">
      <Knob label="这一行" :options="OPTIONS" v-model="chosen" />
    </div>

    <ol class="tc__ops">
      <li v-for="(row, k) in traffic.ops" :key="`${chosen}-${k}`" class="tc__op">
        <span class="tc__num" aria-hidden="true">{{ k + 1 }}</span>
        <span class="tc__what">
          <strong translate="no">{{ row.op.op }}</strong>
          <code translate="no">{{ row.op.code }}</code>
        </span>
        <span class="tc__blocks" aria-hidden="true">
          <i
            v-for="block in blocksOf(row)"
            :key="block.key"
            class="tc__block"
            :class="[`is-${block.kind}`, block.write ? 'is-write' : 'is-read', { 'is-small': block.small }]"
          />
        </span>
        <span class="tc__amounts">{{ amountsOf(row) }}</span>
      </li>
    </ol>

    <dl class="tc__sums">
      <div><dt>算子</dt><dd>{{ traffic.ops.length }} 个</dd></div>
      <div><dt>一共搬</dt><dd>{{ trafficBytes(traffic.total) }}</dd></div>
      <div><dt>其中中间结果</dt><dd>{{ traffic.temp ? trafficBytes(traffic.temp) : '—' }}</dd></div>
      <div><dt>最少要搬</dt><dd>{{ trafficBytes(traffic.least) }}</dd></div>
      <div><dt><RichText text="$\text{一共} / \text{最少}$" /></dt><dd>{{ ratioText(traffic.ratio) }}×</dd></div>
    </dl>

    <div class="tc__bars" aria-hidden="true">
      <span class="tc__bar-name">一共</span>
      <span class="tc__track">
        <span class="tc__fill is-least" :style="{ width: share(traffic.least) }" />
        <span class="tc__fill is-extra" :style="{ width: share(traffic.total - traffic.least) }" />
      </span>
      <span class="tc__bar-name">最少</span>
      <span class="tc__track">
        <span class="tc__fill is-least" :style="{ width: share(traffic.least) }" />
      </span>
    </div>

    <p class="tc__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="tc__verdict">最少要搬只看输入和结果：读到的每个输入读一遍，结果写一遍。多出来的全是中间结果，每个都要写回显存、再读出来。</p>
    <p class="tc__note">实心块是读、空心块是写；带斜线的是中间结果，每块 {{ trafficBytes(X_BYTES) }}，偏置画成小块。横条按 gelu_steps 那一行的一共定长短，斜线那段是多搬的。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-5、2-6 的场景。 */
.tc {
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

.tc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tc__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.tc__rules code {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 一个算子一行：序号、算子和代码、读写块、四类字节 ---------- */

.tc__ops {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tc__op {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) auto;
  grid-template-areas:
    'num what blocks'
    'num amounts amounts';
  align-items: center;
  gap: 2px 10px;
  margin: 0;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tc__num {
  grid-area: num;
  align-self: start;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__what {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  grid-area: what;
  min-width: 0;
}

.tc__what strong {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__what code {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

.tc__blocks {
  display: flex;
  grid-area: blocks;
  align-items: center;
  justify-self: end;
  gap: 3px;
}

.tc__amounts {
  grid-area: amounts;
  color: var(--hg-ink-2);
  font-size: 13px;
}

/* 读是实心块，写是空心块（形状不同，不只靠颜色，01 第 7 节）；输入、输出用强调色，中间结果用琥珀色再加斜线。 */
.tc__block {
  display: inline-block;
  flex: none;
  width: 14px;
  height: 14px;
  border: 2px solid var(--hg-accent-ink);
  border-radius: 2px;
}

.tc__block.is-read {
  background: var(--hg-accent-ink);
}

.tc__block.is-write {
  background: var(--hg-surface);
}

.tc__block.is-temp {
  border-color: var(--hg-amber-ink);
}

.tc__block.is-temp.is-read {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 3px, var(--hg-amber) 3px 5px);
}

.tc__block.is-temp.is-write {
  background: repeating-linear-gradient(45deg, var(--hg-surface) 0 3px, var(--hg-amber) 3px 5px);
}

.tc__block.is-small {
  width: 6px;
  height: 6px;
  border-width: 1px;
}

/* ---------- 汇总：同 hg.traffic 汇总表的几列 ---------- */

.tc__sums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
  gap: 6px;
  margin: 0;
}

.tc__sums div {
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.tc__sums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tc__sums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

/* ---------- 两条横条：一共和最少 ---------- */

.tc__bars {
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 6px 12px;
}

.tc__bar-name {
  color: var(--hg-ink-2);
  font-size: 13px;
  white-space: nowrap;
}

.tc__track {
  display: flex;
  height: 14px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.tc__fill {
  display: block;
  flex: none;
  height: 100%;
}

.tc__fill.is-least {
  background: var(--hg-accent);
}

.tc__fill.is-extra {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.tc__readout {
  min-height: 3.2em;
  margin: 0;
  font-size: 15px;
}

.tc__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.tc__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .tc {
    padding: 16px;
  }

  .tc__op {
    grid-template-columns: 18px minmax(0, 1fr);
    grid-template-areas:
      'num what'
      'num blocks'
      'num amounts';
  }

  .tc__blocks {
    justify-self: start;
  }
}
</style>
