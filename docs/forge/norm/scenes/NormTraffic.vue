<script setup lang="ts">
/**
 * 2-10 探索一「数一数分步写法搬了多少」（关卡自己的 scenes，不用登记组件）：读写字节计数器数 Notebook 的四行。
 * 旋钮一选 RMSNorm 或 LayerNorm，旋钮二选照公式分步写（rms_steps 6 个算子、layer_steps 9 个），还是 PyTorch 自带的一个算子；
 * 下面一个算子一行，列出它读写了什么、各算哪一类，再和「最少要搬」比。
 * 字节按算法数，同 hg.traffic（norm.ts 的 countNormTraffic）：每个算子把读的 Tensor 读一遍、写的写一遍。
 * 不只靠颜色：读是实心、写是空心；中间结果另加斜线。块的形状是 Tensor 的大小：方块和 x 一样大，竖条每行一个数，横条每列一个数。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { TRAFFIC_KINDS, ratioText, trafficBytes } from '../../fusion/fusion.ts'
import {
  EXTENTS, NORM_INPUTS, NORM_LINES, NORM_OUTPUT, NOTEBOOK_SHAPE, countNormTraffic, extentBytes, lineOf, readsOf,
  type NormKind, type NormOpTraffic,
} from '../norm.ts'

const titleId = `${useId()}-title`

const NORM_OPTIONS = [{ value: 'rms', label: 'RMSNorm' }, { value: 'layer', label: 'LayerNorm' }]
const WAY_OPTIONS = [{ value: 'steps', label: '照公式分步写' }, { value: 'fused', label: 'PyTorch 自带' }]
// 默认 RMSNorm 分步写：能跑但不好（03 第 1 节）。
const norm = ref<NormKind>('rms')
const way = ref<'steps' | 'fused'>('steps')

const SHAPE = `${NOTEBOOK_SHAPE.rows} × ${NOTEBOOK_SHAPE.cols}`
const X_TEXT = trafficBytes(extentBytes('full'))
const ROW_TEXT = trafficBytes(extentBytes('row'))
const COL_TEXT = trafficBytes(extentBytes('col'))

const line = computed(() => lineOf(norm.value, way.value === 'fused'))
const traffic = computed(() => countNormTraffic(line.value))
/** 四行里搬得最多的那一行（layer_steps）：两条横条按它定长短，换一行时长短看得出来。 */
const MAX_TOTAL = Math.max(...Object.values(NORM_LINES).map((l) => countNormTraffic(l).total))

type BlockKind = 'input' | 'temp' | 'output'
interface Block {
  key: string
  kind: BlockKind
  write: boolean
  extent: string
}

function blocksOf(row: NormOpTraffic): Block[] {
  const reads = row.op.reads.map((name, k) => ({
    key: `r${k}${name}`,
    kind: (NORM_INPUTS.includes(name) ? 'input' : 'temp') as BlockKind,
    write: false,
    extent: EXTENTS[name],
  }))
  const writes = row.op.writes.map((name, k) => ({
    key: `w${k}${name}`,
    kind: (name === NORM_OUTPUT ? 'output' : 'temp') as BlockKind,
    write: true,
    extent: EXTENTS[name],
  }))
  return [...reads, ...writes]
}

/** 一个算子的读写，按 hg.traffic 的四类写成几小段（没有的那类不写）。 */
function amountsOf(row: NormOpTraffic): string {
  return TRAFFIC_KINDS.filter(({ key }) => row[key] > 0).map(({ key, label }) => `${label} ${trafficBytes(row[key])}`).join(' · ')
}

function share(bytes: number): string {
  return `${((bytes / MAX_TOTAL) * 100).toFixed(2)}%`
}

// 算子之间传的 Tensor，名字和上面每一行的代码一样，按代码写。
const names = (list: readonly string[]) => list.map((name) => `\`${name}\``).join('、')

const readout = computed(() => {
  const t = traffic.value
  const l = t.line
  const total = trafficBytes(t.total)
  const least = trafficBytes(t.least)
  if (l.fused) {
    const op = l.ops[0].op
    const extra = t.rowTemps.length === 1
      ? `另外每行写一个 ${names(t.rowTemps)}（${trafficBytes(t.sums.write_temp)}，反向传播要用）`
      : `另外每行写 ${names(t.rowTemps)} 两个数（一共 ${trafficBytes(t.sums.write_temp)}，反向传播要用）`
    const inputs = names(l.ops[0].reads)
    const when = l.norm === 'rms' ? '在 GPU 上（PyTorch 2.9 起）' : ''
    return `\`${l.code}\` ${when}是一个算子 \`${op}\`：${inputs} 各读一遍，\`y\` 写一遍，${extra}。一共 ${total}，是最少要搬的 ${ratioText(t.ratio)} 倍。`
  }
  const big = t.fullTemps
  const reread = big.filter((name) => readsOf(l, name) > 1)
  const again = reread.length ? `（${names(reread)} 被后面读了 ${readsOf(l, reread[0])} 遍）` : ''
  return `照公式分步写的 ${norm.value === 'rms' ? 'RMSNorm' : 'LayerNorm'} 是 ${l.ops.length} 个算子。中间结果 ${names(big)} 和 \`x\` 一样大，`
    + `各写回显存一遍、再读回来${again}；${names(t.rowTemps)} 每行一个数，每个只有 ${ROW_TEXT}。\`x\` 本身读了 ${readsOf(l, 'x')} 遍。`
    + `一共 ${total}，是最少要搬（${least}）的 ${ratioText(t.ratio)} 倍。`
})
</script>

<template>
  <section class="nt" :aria-labelledby="titleId">
    <header class="nt__head">
      <span class="nt__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="nt__title">读写字节计数器：Norm 的四行</strong>
      <span class="nt__tag">按算法数</span>
    </header>
    <p class="nt__rules">
      <code translate="no">x</code> 是 {{ SHAPE }} 的 FP32（{{ X_TEXT }}），<code translate="no">w</code>、<code translate="no">b</code> 每列一个数（{{ COL_TEXT }}）。每个算子把读的 Tensor 读一遍、写的写一遍，同 <code translate="no">hg.traffic</code> 分四类记账。
    </p>

    <div class="nt__knobs">
      <Knob label="Norm" :options="NORM_OPTIONS" v-model="norm" />
      <Knob label="写法" :options="WAY_OPTIONS" v-model="way" />
    </div>

    <p class="nt__code"><code translate="no">{{ line.code }}</code></p>

    <ol class="nt__ops">
      <li v-for="(row, k) in traffic.ops" :key="`${line.name}-${k}`" class="nt__op">
        <span class="nt__num" aria-hidden="true">{{ k + 1 }}</span>
        <span class="nt__what">
          <strong translate="no">{{ row.op.op }}</strong>
          <code translate="no">{{ row.op.code }}</code>
        </span>
        <span class="nt__blocks" aria-hidden="true">
          <i
            v-for="block in blocksOf(row)"
            :key="block.key"
            class="nt__block"
            :class="[`is-${block.kind}`, `is-${block.extent}`, block.write ? 'is-write' : 'is-read']"
          />
        </span>
        <span class="nt__amounts">{{ amountsOf(row) }}</span>
      </li>
    </ol>

    <dl class="nt__sums">
      <div><dt>算子</dt><dd>{{ traffic.ops.length }} 个</dd></div>
      <div><dt>一共搬</dt><dd>{{ trafficBytes(traffic.total) }}</dd></div>
      <div><dt>其中中间结果</dt><dd>{{ trafficBytes(traffic.temp) }}</dd></div>
      <div><dt>最少要搬</dt><dd>{{ trafficBytes(traffic.least) }}</dd></div>
      <div><dt><RichText text="$\text{一共} / \text{最少}$" /></dt><dd>{{ ratioText(traffic.ratio) }}×</dd></div>
    </dl>

    <div class="nt__bars" aria-hidden="true">
      <span class="nt__bar-name">一共</span>
      <span class="nt__track">
        <span class="nt__fill is-least" :style="{ width: share(traffic.least) }" />
        <span class="nt__fill is-extra" :style="{ width: share(traffic.total - traffic.least) }" />
      </span>
      <span class="nt__bar-name">最少</span>
      <span class="nt__track">
        <span class="nt__fill is-least" :style="{ width: share(traffic.least) }" />
      </span>
    </div>

    <p class="nt__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="nt__verdict">多搬的大头是和 <code translate="no">x</code> 一样大的中间结果，其余是 <code translate="no">x</code> 多读的一遍。统计量每行只有一两个数，进出显存花不了多少；把整行的活合进一个 kernel，大的中间结果就不用落进显存。</p>
    <p class="nt__note">
      实心是读、空心是写，带斜线的是中间结果。方块和 <code translate="no">x</code> 一样大（{{ X_TEXT }}），竖条每行一个数（{{ ROW_TEXT }}），横条每列一个数（{{ COL_TEXT }}）。横条图按 layer_steps 那一行的一共定长短，斜线那段是多搬的。F.rms_norm 按 GPU 上的一个算子画，在 CPU 上它还是分步的 6 个算子。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 到 2-9 的场景；一个算子一行的版式同 2-7 的 TrafficCounter。 */
.nt {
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

.nt__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.nt__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.nt__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.nt__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.nt__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.nt__rules code,
.nt__code code {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.nt__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.nt__code {
  margin: 0;
  color: var(--hg-ink-2);
  overflow-wrap: anywhere;
}

/* ---------- 一个算子一行：序号、算子和代码、读写块、四类字节 ---------- */

.nt__ops {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.nt__op {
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

.nt__num {
  grid-area: num;
  align-self: start;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.nt__what {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  grid-area: what;
  min-width: 0;
}

.nt__what strong {
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.nt__what code {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

.nt__blocks {
  display: flex;
  grid-area: blocks;
  align-items: center;
  justify-self: end;
  gap: 4px;
}

.nt__amounts {
  grid-area: amounts;
  color: var(--hg-ink-2);
  font-size: 13px;
}

/*
 * 读是实心块，写是空心块（形状不同，不只靠颜色，01 第 7 节）；输入、输出用强调色，中间结果用琥珀色再加斜线。
 * 块的形状是 Tensor 的大小：和 x 一样大是方块，每行一个数是竖条，每列一个数是横条。
 */
.nt__block {
  display: inline-block;
  flex: none;
  width: 14px;
  height: 14px;
  border: 2px solid var(--hg-accent-ink);
  border-radius: 2px;
}

.nt__block.is-row {
  width: 5px;
}

.nt__block.is-col {
  height: 5px;
}

.nt__block.is-read {
  background: var(--hg-accent-ink);
}

.nt__block.is-write {
  background: var(--hg-surface);
}

.nt__block.is-temp {
  border-color: var(--hg-amber-ink);
}

.nt__block.is-temp.is-read {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 3px, var(--hg-amber) 3px 5px);
}

.nt__block.is-temp.is-write {
  background: repeating-linear-gradient(45deg, var(--hg-surface) 0 3px, var(--hg-amber) 3px 5px);
}

/* 细条放不下斜线：读是实心琥珀色，写照样空心。 */
.nt__block.is-temp.is-read.is-row {
  background: var(--hg-amber-ink);
}

.nt__block.is-temp.is-write.is-row {
  background: var(--hg-surface);
}

/* ---------- 汇总：同 hg.traffic 汇总表的几列 ---------- */

.nt__sums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
  gap: 6px;
  margin: 0;
}

.nt__sums div {
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.nt__sums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.nt__sums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 15px;
  font-weight: 700;
}

/* ---------- 两条横条：一共和最少 ---------- */

.nt__bars {
  display: grid;
  grid-template-columns: auto 1fr;
  align-items: center;
  gap: 6px 12px;
}

.nt__bar-name {
  color: var(--hg-ink-2);
  font-size: 13px;
  white-space: nowrap;
}

.nt__track {
  display: flex;
  height: 14px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.nt__fill {
  display: block;
  flex: none;
  height: 100%;
}

.nt__fill.is-least {
  background: var(--hg-accent);
}

.nt__fill.is-extra {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.nt__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.nt__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.nt__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .nt {
    padding: 16px;
  }

  .nt__op {
    grid-template-columns: 18px minmax(0, 1fr);
    grid-template-areas:
      'num what'
      'num blocks'
      'num amounts';
  }

  .nt__blocks {
    justify-self: start;
  }
}
</style>
