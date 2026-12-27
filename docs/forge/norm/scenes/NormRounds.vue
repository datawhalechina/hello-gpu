<script setup lang="ts">
/**
 * 2-10 探索二「一行交给一组」（关卡自己的 scenes，不用登记组件）：Notebook 用 hg.rounds 记的四轮 RMSNorm，一轮一行。
 * 旋钮一选「记到第几轮」，像 rounds.add 那样一轮轮加进来，最新的一轮在下面解读；开关二选 two_pass 第二遍读 x 时，
 * 这一行还在不在缓存里。每行按算法数（norm.ts 的 roundPlan）：启动几个 kernel、x 从显存读几遍、一共读写显存多少
 * （steps、torch 按计数器，自己写的 kernel 照代码数，w 按一遍算），按峰值带宽最快多久，按字节算比上一轮快几倍。
 * 峰值同 2-4（usePeak：你的卡 → 档案馆 → 标称，标称时标「示意」）。耗时要在真卡上量，这里只给按字节算的估计。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { stageById } from '@course/outline.ts'
import { msText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import { ratioText, trafficBytes } from '../../fusion/fusion.ts'
import { ROUNDS, ROUND_DEFAULT, fastestMs, roundPlan, roundsBytesMoved, type RoundName } from '../norm.ts'

const titleId = `${useId()}-title`
const ROOF = stageById('forge-roofline')
const CARD_HREF = withBase(`/forge/${ROOF.slug}/#gpu-card`)
const { mine: hasMine, peak, showReference } = usePeak()

const ROUND_TEXT: Readonly<Record<RoundName, string>> = {
  steps: '照公式分步写，一步一个 kernel',
  two_pass: '一组管一行，合成一个 kernel',
  one_read: '整行留在寄存器里',
  torch: 'PyTorch 自带的，拿来作参照',
}
const OPTIONS = ROUNDS.map((name, k) => ({ value: name, label: `${k + 1} ${name}` }))
const upto = ref<RoundName>(ROUND_DEFAULT)
// 默认第二遍回显存：按读两遍都回显存算，开关打开看缓存截住的情况。
const cached = ref(false)

const uptoIndex = computed(() => ROUNDS.indexOf(upto.value))
const plans = computed(() => ROUNDS.map((name) => roundPlan(name, cached.value)))

const rows = computed(() => plans.value.slice(0, uptoIndex.value + 1).map((plan, k) => {
  const prev = k > 0 ? plans.value[k - 1] : null
  return {
    plan,
    k: k + 1,
    text: ROUND_TEXT[plan.name],
    ms: msText(fastestMs(plan.bytes, peak.value.gbps)),
    faster: prev ? `${ratioText(prev.bytes / plan.bytes)}×` : '—',
    width: `${((plan.bytes / plans.value[0].bytes) * 100).toFixed(2)}%`,
    latest: k === uptoIndex.value,
  }
}))

const source = computed(() => {
  const p = peak.value
  if (p.source === 'card') return `按你的卡算：hg.peak() 测的 ${sig(p.gbps)} GB/s`
  if (p.source === 'archive') return `按实验档案馆里 ${ROOF.code} 关的记录算：${p.device}，${sig(p.gbps)} GB/s`
  return `按 ${p.device} 的标称带宽算（示意）：${sig(p.gbps)} GB/s`
})

const readout = computed(() => {
  const [steps, two, one, torch] = plans.value
  const times = (a: number, b: number) => `${ratioText(a / b)} 倍`
  switch (upto.value) {
    case 'steps':
      return `第 1 轮：照公式分步写，${steps.kernels} 个 kernel 一个接一个，中间结果 \`p\`、\`t\` 和 \`x\` 一样大，进出显存。一共 ${trafficBytes(steps.bytes)}，`
        + `按峰值带宽最快 ${msText(fastestMs(steps.bytes, peak.value.gbps))}。Notebook 表里的带宽按最少要搬的 ${trafficBytes(roundsBytesMoved())} 算，`
        + `steps 实际搬的是它的 ${times(steps.bytes, roundsBytesMoved())}。`
    case 'two_pass': {
      const common = `第 2 轮：${steps.kernels} 个算子合成一个 kernel。\`r\` 每行一个数，组里合好发给每个线程，不进显存；中间结果也都没了。`
      if (cached.value) {
        return `${common}第二遍读的是这一组刚读过的那一行，还在缓存里，不回显存：一共 ${trafficBytes(two.bytes)}，按字节算比 steps 快 ${times(steps.bytes, two.bytes)}。`
      }
      const hit = roundPlan('two_pass', true)
      return `${common}\`x\` 读两遍、\`y\` 写一遍，一共 ${trafficBytes(two.bytes)}：按字节算比 steps 快 ${times(steps.bytes, two.bytes)}。`
        + `第二遍要是在缓存里，只搬 ${trafficBytes(hit.bytes)}，快 ${times(steps.bytes, hit.bytes)}。Notebook 表里「比上一轮快」落在哪？`
    }
    case 'one_read':
      if (cached.value) {
        return `第 3 轮：整行读进寄存器，第二遍从寄存器里拿。two_pass 的第二遍本来就在缓存里，两轮搬的一样多（${trafficBytes(one.bytes)}）：`
          + '省下的只是从缓存再读一遍的时间。'
      }
      return `第 3 轮：整行读进寄存器，第二遍从寄存器里拿，\`x\` 只读一遍：一共 ${trafficBytes(one.bytes)}，按字节算比 two_pass 快 ${times(two.bytes, one.bytes)}。`
    case 'torch':
      return `第 4 轮：\`F.rms_norm\` 在 GPU 上也是一个 kernel（\`_fused_rms_norm\`），计数器数出 ${trafficBytes(torch.bytes)}，只比最少要搬的多写每行一个 rstd。`
        + 'one_read 离它还差多少，看 Notebook 表里最后两行。'
  }
})
</script>

<template>
  <section class="nr" :aria-labelledby="titleId">
    <header class="nr__head">
      <span class="nr__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="nr__title">逐轮记录本：RMSNorm 的四轮</strong>
      <span class="nr__tag">{{ peak.source === 'spec' ? '示意' : '按峰值算' }}</span>
    </header>
    <p class="nr__rules">
      Notebook 用 <code translate="no">hg.rounds</code> 一轮轮记。每轮读写显存多少按算法数：分步写的和 torch 的按计数器，自己写的 kernel 照代码数。最快多久按峰值带宽算，是个估计。
    </p>

    <div class="nr__knobs">
      <Knob label="记到第几轮" code="rounds.add" :options="OPTIONS" v-model="upto" />
      <Knob label="two_pass 第二遍读 `x`" mode="switch" on="在缓存里" off="回显存" v-model="cached" />
      <p class="nr__source">
        <span>{{ source }}</span>
        <button v-if="hasMine" type="button" class="nr__switch" @click="showReference = !showReference">
          {{ peak.source === 'card' ? '看参考值' : '换回我的卡' }}
        </button>
        <a v-else :href="CARD_HREF">在 {{ ROOF.code }} 关导入带峰值的 GPU 卡片，就按你的卡算</a>
      </p>
    </div>

    <ol class="nr__rows">
      <li v-for="row in rows" :key="row.plan.name" class="nr__row" :class="{ 'is-latest': row.latest, 'is-own': row.plan.own }">
        <span class="nr__num" aria-hidden="true">{{ row.k }}</span>
        <span class="nr__name">
          <strong translate="no">{{ row.plan.name }}</strong>
          <span>{{ row.text }}</span>
          <code translate="no">{{ row.plan.code }}</code>
        </span>
        <span class="nr__track" aria-hidden="true">
          <span class="nr__fill" :style="{ width: row.width }" />
        </span>
        <dl class="nr__nums">
          <div><dt>kernel</dt><dd>{{ row.plan.kernels }} 个</dd></div>
          <div><dt>读 <code translate="no">x</code></dt><dd>{{ row.plan.xReads }} 遍</dd></div>
          <div><dt>读写显存</dt><dd>{{ trafficBytes(row.plan.bytes) }}</dd></div>
          <div><dt>最快</dt><dd>{{ row.ms }}</dd></div>
          <div><dt>比上一轮快</dt><dd>{{ row.faster }}</dd></div>
        </dl>
      </li>
    </ol>

    <p class="nr__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="nr__verdict">融合把统计量和中间结果都留在了组里，剩下要搬的只有读 <code translate="no">x</code>、写 <code translate="no">y</code>。两轮差几倍，先拿字节之比估一个上限，再看 Notebook 量到多少。</p>
    <p class="nr__note">最快多久只按搬的字节算，没算启动和计算，也没扣掉缓存截住的读写。峰值是拷贝测的，不是上限：Notebook 量到的可能慢一些，也可能快一点。<code translate="no">w</code> 只有 16.4 KB，每组都读它，按一遍算。横条按 steps 那一轮定长短。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 到 2-9 的场景；一轮一行的版式同 2-8 的 RoundBook。 */
.nr {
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

.nr__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.nr__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.nr__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.nr__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.nr__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.nr__rules code {
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.nr__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.nr__source {
  display: flex;
  flex: 1 1 100%;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 12px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.nr__switch {
  padding: 2px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-body);
  font-size: 13px;
  cursor: pointer;
}

.nr__switch:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* ---------- 一轮一行：序号、名字、横条、几列数 ---------- */

.nr__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.nr__row {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr);
  grid-template-areas:
    'num name'
    'num track'
    'num nums';
  gap: 6px 10px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.nr__row.is-latest {
  border-color: var(--hg-accent-ink);
}

.nr__num {
  grid-area: num;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.nr__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  grid-area: name;
  min-width: 0;
  font-size: 14px;
}

.nr__name strong {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.nr__name code {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  overflow-wrap: anywhere;
}

.nr__track {
  display: flex;
  grid-area: track;
  height: 12px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

.nr__fill {
  display: block;
  flex: none;
  height: 100%;
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

/* 自己写的 kernel 用强调色实心，分步写的和 torch 的用琥珀色斜线：不只靠颜色区分。 */
.nr__row.is-own .nr__fill {
  background: var(--hg-accent);
}

.nr__nums {
  display: grid;
  grid-area: nums;
  grid-template-columns: repeat(auto-fit, minmax(84px, 1fr));
  gap: 4px 10px;
  margin: 0;
}

.nr__nums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.nr__nums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}

.nr__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.nr__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.nr__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .nr {
    padding: 16px;
  }
}
</style>
