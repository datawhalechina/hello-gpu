<script setup lang="ts">
/**
 * 铸造城 Boss 探索三「先评一版对但不够快的」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第三段的
 * task.check(start)、task.compare(start)。
 *
 * 评测两步：先过七种形状（起点都过了：参考记录里两条路线都 ✓ 7/7），再在 16384×4096 上和 torch、拷贝一起计时。对比表三行
 * 同 task.compare：读写显存照代码数（boss.ts 的 scoreRows），最快多久按 2-4 的峰值带宽（usePeak），「相对 torch」按字节估
 * （torch 搬的 ÷ 这一行搬的）。旋钮一选算子（v-model，整页共用），开关二选起点后几遍读 x 回不回显存（2-9、2-10 讲过：读的是
 * 这一组刚读过的那一行）。真卡上量的耗时照参考记录（START_MS），写在说明里。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { msText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import { ratioText, trafficBytes } from '../../fusion/fusion.ts'
import { fastestMs } from '../../norm/norm.ts'
import { OP_INFO, OP_OPTIONS, START_MS, START_READS, TIMING_SHAPE, scoreRows, type OpName } from '../boss.ts'

const props = defineProps<{ modelValue: OpName }>()
const emit = defineEmits<{ 'update:modelValue': [value: OpName] }>()
const op = computed({ get: () => props.modelValue, set: (value: OpName) => emit('update:modelValue', value) })

const titleId = `${useId()}-title`
const { peak } = usePeak()
// 默认按后几遍都回显存算：能跑但不好的那一头，开关打开看缓存截住的情况。
const cached = ref(false)
const rereads = computed(() => START_READS[op.value] > 1)

const ROW_TEXT = { torch: '要打败的 torch 写法', start: '起点：七种形状都对', copy: '屋顶：读一遍、写一遍' } as const

const rows = computed(() => {
  const all = scoreRows(op.value, cached.value && rereads.value)
  const torch = all[0].bytes
  const most = Math.max(...all.map((row) => row.bytes))
  return all.map((row) => ({
    ...row,
    text: ROW_TEXT[row.name],
    ms: msText(fastestMs(row.bytes, peak.value.gbps)),
    vsTorch: ratioText(torch / row.bytes),
    width: `${((row.bytes / most) * 100).toFixed(2)}%`,
  }))
})

const readout = computed(() => {
  const [torch, start] = scoreRows(op.value, cached.value && rereads.value)
  const vs = ratioText(torch.bytes / start.bytes)
  switch (op.value) {
    case 'bias_gelu':
      return `起点读 $x$、$b$，写 \`out\` 各一遍，搬的字节已经是最少的：按字节估，「相对 torch」是 ${vs}。可它的 GELU 按 double 算，`
        + '慢在运算上，字节估不出来：这一版比 torch 快还是慢，看 Notebook 表里「相对 torch」那一列。'
    case 'softmax':
      return cached.value
        ? `后两遍读的是这一组刚读过的那一行（16 KB），要是还在缓存里，起点只从显存搬 ${trafficBytes(start.bytes)}，和 torch 一样多：`
          + '差距落在从缓存再读两遍上，要在真卡上量。'
        : `three_pass 读三遍 $x$：最大值、指数和、写输出各一遍。三遍都从显存读，一共 ${trafficBytes(start.bytes)}，按字节估只有 torch 的 ${vs}。`
    case 'rms_norm':
      return cached.value
        ? `第二遍读的是这一组刚读过的那一行，要是还在缓存里，起点只从显存搬 ${trafficBytes(start.bytes)}，和 torch 差不多：差距落在从缓存再读一遍上。`
        : `rms_two 读两遍 $x$：平方和一遍、写输出一遍。两遍都从显存读，一共 ${trafficBytes(start.bytes)}，按字节估是 torch 的 ${vs}。`
  }
  return ''
})
</script>

<template>
  <section class="fb" :aria-labelledby="titleId">
    <header class="fb__head">
      <span class="fb__eyebrow" aria-hidden="true">SCORE</span>
      <strong :id="titleId" class="fb__title">先评一版：起点对，但够不够快</strong>
      <span class="fb__tag">{{ peak.source === 'spec' ? '示意' : '按峰值算' }}</span>
    </header>
    <p class="fb__rules">
      同 Notebook 的 <code translate="no">task.check(start)</code>、<code translate="no">task.compare(start)</code>：先过七种形状，过了才在 {{ TIMING_SHAPE }} 上和 torch、拷贝一起计时。读写显存照代码数，最快多久按峰值带宽算，「相对 torch」是 <RichText text="$\text{torch 搬的} / \text{这一行搬的}$。" />
    </p>

    <div class="fb__knobs">
      <Knob label="算子" code="OP" :options="OP_OPTIONS" v-model="op" />
      <Knob label="起点后几遍读 $x$" mode="switch" on="在缓存里" off="从显存读" :disabled="!rereads" v-model="cached" />
    </div>

    <ol class="ss__steps">
      <li class="ss__step is-pass">
        <span class="ss__num" aria-hidden="true">1</span>
        <span class="ss__step-text"><strong>校验</strong>（起点：{{ OP_INFO[op].start }}）：七种形状 <span class="fb__state">✓ 7/7</span>，过了，进下一步。</span>
      </li>
      <li class="ss__step">
        <span class="ss__num" aria-hidden="true">2</span>
        <span class="ss__step-text"><strong>计时</strong>：对比表三行，起点从显存读 <RichText text="$x$" /> {{ rows[1].xReads }} 遍。</span>
      </li>
    </ol>

    <ol class="ss__rows">
      <li v-for="row in rows" :key="row.name" class="ss__row" :class="`is-${row.name}`">
        <span class="ss__name">
          <strong translate="no">{{ row.name }}</strong>
          <span>{{ row.text }}</span>
        </span>
        <span class="ss__track" aria-hidden="true">
          <span class="ss__fill" :style="{ width: row.width }" />
        </span>
        <dl class="ss__nums">
          <div><dt>读 <RichText text="$x$" /></dt><dd>{{ row.xReads }} 遍</dd></div>
          <div><dt>读写显存</dt><dd>{{ trafficBytes(row.bytes) }}</dd></div>
          <div><dt>最快</dt><dd>{{ row.ms }}</dd></div>
          <div><dt>相对 torch（按字节）</dt><dd>{{ row.vsTorch }}</dd></div>
        </dl>
      </li>
    </ol>

    <p class="fb__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="fb__verdict">起点对，所以计时；它也是挑战里 Agent 的起点。你的版本「相对 torch」不小于 1 只是最起码的，报告还要看快出的幅度够不够大。</p>
    <p class="fb__note">
      按 {{ sig(peak.gbps) }} GB/s 的峰值带宽算，只算搬数据，没算启动和计算。{{ !rereads ? '这个算子的起点只读一遍 x，开关不起作用。' : '' }}真卡上量的在 Notebook 的对比表里：参考记录（RX 9070 XT）里 torch {{ START_MS[op].torch }} ms，起点 {{ START_MS[op].start }} ms（Triton 路线的起点 {{ START_MS[op].tritonStart }} ms），拷贝 {{ START_MS[op].copy }} ms。
    </p>
  </section>
</template>

<style scoped src="./scene.css"></style>

<style scoped>
.ss__steps,
.ss__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ss__step {
  display: flex;
  align-items: baseline;
  gap: 10px;
  margin: 0;
  font-size: 15px;
}

.ss__num {
  flex: none;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.ss__row {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ss__row.is-start {
  border-color: var(--hg-accent-ink);
  box-shadow: inset 3px 0 0 var(--hg-accent-ink);
}

.ss__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  font-size: 14px;
}

.ss__name strong {
  font-family: var(--hg-font-mono);
}

.ss__track {
  display: flex;
  height: 12px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

/* torch 琥珀色斜线，起点强调色实心，拷贝灰色：名字后面也写着是哪一行。 */
.ss__fill {
  display: block;
  flex: none;
  height: 100%;
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.ss__row.is-start .ss__fill {
  background: var(--hg-accent);
}

.ss__row.is-copy .ss__fill {
  background: var(--hg-ink-3);
}

.ss__nums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
  gap: 4px 10px;
  margin: 0;
}

.ss__nums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.ss__nums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}
</style>
