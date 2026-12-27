<script setup lang="ts">
/**
 * 铸造城 Boss 探索一「侦察三个对手」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第一段的 hg.traffic。
 *
 * 四行同 Notebook：拷贝一遍 x（屋顶）和三个 torch 写法。每行按算法数读写显存多少（boss.ts 的 scoutRow，同 hg.traffic），
 * 按峰值带宽最快多久（2-4 的 usePeak：你的卡 → 档案馆 → 标称，标称时标「示意」）。旋钮选一个对手（v-model，整页共用：
 * 后面的场景、起手代码、Agent 回放都跟着它），选中的那一行在下面解读。真卡上 torch 离屋顶多远要在 Notebook 里量。
 */
import { computed, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { stageById } from '@course/outline.ts'
import { msText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import { ratioText, trafficBytes } from '../../fusion/fusion.ts'
import { fastestMs } from '../../norm/norm.ts'
import { OP_INFO, OP_OPTIONS, SCOUT_LINES, scoutRow, type OpName } from '../boss.ts'

const props = defineProps<{ modelValue: OpName }>()
const emit = defineEmits<{ 'update:modelValue': [value: OpName] }>()
const op = computed({ get: () => props.modelValue, set: (value: OpName) => emit('update:modelValue', value) })

const titleId = `${useId()}-title`
const ROOF = stageById('forge-roofline')
const CARD_HREF = withBase(`/forge/${ROOF.slug}/#gpu-card`)
const { mine: hasMine, peak, showReference } = usePeak()

const ROWS = SCOUT_LINES.map((name) => scoutRow(name))
const MAX_TOTAL = Math.max(...ROWS.map((row) => row.total))
const COPY = ROWS[0]

const rows = computed(() => ROWS.map((row) => ({
  ...row,
  roof: row.name === 'copy',
  picked: row.name === op.value,
  kernels: row.ops.length,
  ms: msText(fastestMs(row.total, peak.value.gbps)),
  width: `${((row.total / MAX_TOTAL) * 100).toFixed(2)}%`,
})))

const source = computed(() => {
  const p = peak.value
  if (p.source === 'card') return `按你的卡算：hg.peak() 测的 ${sig(p.gbps)} GB/s`
  if (p.source === 'archive') return `按实验档案馆里 ${ROOF.code} 关的记录算：${p.device}，${sig(p.gbps)} GB/s`
  return `按 ${p.device} 的标称带宽算（示意）：${sig(p.gbps)} GB/s`
})

const readout = computed(() => {
  const row = ROWS.find((r) => r.name === op.value)!
  const fused = msText(fastestMs(row.least, peak.value.gbps))
  switch (op.value) {
    case 'bias_gelu':
      return `F.gelu(x + b) 是两个 kernel：$x + b$ 的结果 v 先写回显存，GELU 再把它读回来。一共 ${trafficBytes(row.total)}，`
        + `是最少要搬的 ${ratioText(row.ratio)} 倍。一个 kernel 算完只搬 ${trafficBytes(row.least)}，按峰值最快 ${fused}：`
        + `按字节算，最多比 torch 快 ${ratioText(row.ratio)} 倍。`
    case 'softmax':
      return `torch.softmax 在 GPU 上是一个 kernel（aten::_softmax），计数器数出它只搬最少的 ${trafficBytes(row.total)}。`
        + '按字节算没有可省的：要赢，你的 kernel 得比它更贴近屋顶。kernel 里面读了几遍 $x$，计数器看不见，要看耗时。'
    case 'rms_norm':
      return `F.rms_norm 在 GPU 上也是一个 kernel（aten::_fused_rms_norm），只比最少要搬的多写每行一个 rstd：`
        + `一共 ${trafficBytes(row.total)}，${ratioText(row.ratio)} 倍。按字节算没有可省的，要赢只能比它更贴近屋顶。`
  }
  return ''
})
</script>

<template>
  <section class="fb" :aria-labelledby="titleId">
    <header class="fb__head">
      <span class="fb__eyebrow" aria-hidden="true">SCOUT</span>
      <strong :id="titleId" class="fb__title">侦察：三个对手各搬了多少</strong>
      <span class="fb__tag">{{ peak.source === 'spec' ? '示意' : '按峰值算' }}</span>
    </header>
    <p class="fb__rules">
      同 Notebook 的 <code translate="no">hg.traffic</code>：<RichText text="$x$" /> 是 16384 × 4096 的 FP32，每个算子把读的读一遍、写的写一遍。最快多久只按搬的字节和峰值带宽算，是耗时的下限。
    </p>

    <div class="fb__knobs">
      <Knob label="选一个对手" code="OP" :options="OP_OPTIONS" v-model="op" />
      <p class="sc__source">
        <span>{{ source }}</span>
        <button v-if="hasMine" type="button" class="sc__switch" @click="showReference = !showReference">
          {{ peak.source === 'card' ? '看参考值' : '换回我的卡' }}
        </button>
        <a v-else :href="CARD_HREF">在 {{ ROOF.code }} 关导入带峰值的 GPU 卡片，就按你的卡算</a>
      </p>
    </div>

    <ol class="sc__rows">
      <li v-for="row in rows" :key="row.name" class="sc__row" :class="{ 'is-picked': row.picked, 'is-roof': row.roof }">
        <span class="sc__name">
          <strong translate="no">{{ row.name }}</strong>
          <span v-if="row.roof">屋顶：读一遍、写一遍</span>
          <span v-else-if="row.picked">你选的对手</span>
          <code translate="no">{{ row.code }}</code>
        </span>
        <span class="sc__track" aria-hidden="true">
          <span class="sc__fill" :style="{ width: row.width }" />
        </span>
        <dl class="sc__nums">
          <div><dt>GPU 上的算子</dt><dd>{{ row.kernels }} 个</dd></div>
          <div><dt>一共</dt><dd>{{ trafficBytes(row.total) }}</dd></div>
          <div><dt><RichText text="$\text{一共} / \text{最少}$" /></dt><dd>{{ ratioText(row.ratio) }}</dd></div>
          <div><dt>最快</dt><dd>{{ row.ms }}</dd></div>
        </dl>
      </li>
    </ol>

    <p class="fb__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="fb__verdict">计数器告诉你 torch 多搬了几倍；torch 离屋顶多远，要拿它的耗时和拷贝比。差得越多，越好打。</p>
    <p class="fb__note">
      横条按一共搬的字节定长短。{{ OP_INFO.rms_norm.torch }} 按 GPU 上的一个算子画：PyTorch 2.9 起它在 GPU 上是 _fused_rms_norm，CPU 上分 6 步算。拷贝 {{ trafficBytes(COPY.total) }}，四行真实的耗时在 Notebook 里量。
    </p>
  </section>
</template>

<style scoped src="./scene.css"></style>

<style scoped>
.sc__source {
  display: flex;
  flex: 1 1 100%;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 12px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.sc__switch {
  padding: 2px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-family: var(--hg-font-body);
  font-size: 13px;
  cursor: pointer;
}

.sc__switch:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.sc__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.sc__row {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.sc__row.is-picked {
  border-color: var(--hg-accent-ink);
  box-shadow: inset 3px 0 0 var(--hg-accent-ink);
}

.sc__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  min-width: 0;
  font-size: 14px;
}

.sc__name strong {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.sc__name code {
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sc__track {
  display: flex;
  height: 12px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
}

/* torch 的写法用琥珀色斜线，屋顶（拷贝）用强调色实心：不只靠颜色区分，名字后面也写着。 */
.sc__fill {
  display: block;
  flex: none;
  height: 100%;
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.sc__row.is-roof .sc__fill {
  background: var(--hg-accent);
}

.sc__nums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
  gap: 4px 10px;
  margin: 0;
}

.sc__nums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.sc__nums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}
</style>
