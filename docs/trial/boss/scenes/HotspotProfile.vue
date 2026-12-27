<script setup lang="ts">
/**
 * 试炼场 Boss 探索一「前向的时间花在哪」（关卡自己的 scenes，不用登记组件）：对应 Notebook 动手第一段的 boss.profile(net, h)。
 *
 * 一次前向分五处（同 trialboss.SITES），每处一行：GPU 上多少毫秒、占前向、屋顶、到屋顶、最多省、前向最多快，列同 profile 的表。
 * 旋钮选「只把哪一处做到屋顶」，下面两根横条是原来的前向和做完以后的前向。每一处的 kernel 数和耗时是这一关参考记录里
 * boss.profile 的读数（reference.data.ts）；屋顶按算法数的字节和次数（boss.ts 的 siteBill）、同一次运行测的峰值算（profileFrom）。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { msText, percentText, sig } from '../../../forge/roofline/roofline.ts'
import { KIND_TEXT, SITES, SITE_INFO, profileFrom, rowOf, type Site } from '../boss.ts'
import { data as REF } from '../reference.data.ts'

const titleId = `${useId()}-title`
const TILING = stageById('trial-gemm-tiling')
const MATRIX = stageById('trial-gemm-matrix-cores')
const ATTN = stageById('trial-attention')
const FUSION = stageById('forge-fusion')
const STAGE_HREF = withBase(archiveHref(REF.entries[REF.profileRoute]))

const profile = profileFrom(REF.profile.sites, REF.profile.peak)
const NAMES = Object.fromEntries(REF.profile.sites.map((s) => [s.site, s.names.join('、')])) as Record<Site, string>
/** 每一处「最多省」「前向最多快」的写法：省 0 的写 0 ms；倍数一律三位小数，1.000 和 1.045 放在一起比得出来。 */
const TEXTS = Object.fromEntries(profile.rows.map((row) => [row.site, {
  saved: row.savedMs > 0 ? msText(row.savedMs) : '0 ms',
  bound: row.bound.toFixed(3),
}])) as Record<Site, { saved: string; bound: string }>

const SITE_OPTIONS = SITES.map((site) => ({ value: site, label: SITE_INFO[site].short }))
// 默认停在占得最多的矩阵乘：看上去最该改，其实最改不动（能跑但不好，03 第 1 节）。
const site = ref<Site>('matmul')
const norm = rowOf(profile, 'rms_norm')
const chosen = computed(() => profile.rows.find((row) => row.site === site.value)!)
const afterMs = computed(() => profile.totalMs - chosen.value.savedMs)

const rows = computed(() => profile.rows.map((row) => ({
  row,
  info: SITE_INFO[row.site],
  calls: `一次前向调用 ${row.calls} 次，启动 ${row.kernels} 个 kernel`,
  nums: [
    ['GPU', msText(row.ms)],
    ['占前向', percentText(row.share)],
    ['屋顶', msText(row.roofMs)],
    ['到屋顶', percentText(row.ofRoof)],
    ['最多省', TEXTS[row.site].saved],
    ['前向最多快', `${TEXTS[row.site].bound}×`],
  ],
})))

/** 横条的一段：按占原来前向的比例定宽；做到屋顶的那一处只剩屋顶那么长。 */
const segments = (shrunk: Site | null) => profile.rows.map((row) => {
  const ms = row.site === shrunk ? row.roofMs : row.ms
  return { site: row.site, width: `${((ms / profile.totalMs) * 100).toFixed(3)}%` }
})
const before = segments(null)
const after = computed(() => segments(site.value))
const savedWidth = computed(() => `${((chosen.value.savedMs / profile.totalMs) * 100).toFixed(3)}%`)

const barLabel = computed(() => `原来一次前向 ${msText(profile.totalMs)}；只把${SITE_INFO[site.value].short}做到屋顶以后 ${msText(afterMs.value)}`)

const readout = computed(() => {
  const row = chosen.value
  const head = `只把${SITE_INFO[row.site].short}做到屋顶：省 ${TEXTS[row.site].saved}，前向最多快 ${TEXTS[row.site].bound} 倍。`
  switch (row.site) {
    case 'matmul':
      return `${head}可它是库的 kernel（参考记录里是 ${NAMES.matmul}），FP32 的矩阵乘只到屋顶的 ${percentText(row.ofRoof)}：RDNA4 的矩阵指令不支持 FP32（${MATRIX.code} 关），${TILING.code} 关自己写的 GEMM 门槛是追上 torch.mm 的一半。在它身上省时间要换精度，不在本关。`
    case 'attention':
      return `${head}注意力也是库的：SDPA 按输入挑后端（${ATTN.code} 关）。参考记录里每层是一个 attn_fwd，再加一个换布局的 kernel（${NAMES.attention}）；同样形状的 FP32 输入，hg.sdpa 说默认挑 ${REF.profile.sdpaDefault}。它只到屋顶的 ${percentText(row.ofRoof)}，和矩阵乘一样，要省得换精度、换后端，不在本关。`
    case 'rms_norm':
      return `${head}照公式写的 6 个算子每次调用把和 \`x\` 一样大的数据读写 7 遍，最少只要 2 遍：实测只到屋顶的 ${percentText(row.ofRoof)}。照公式写的三处里它省得最多，挑战就做它。`
    case 'silu_mul':
      return `${head}silu 写出的中间结果再被相乘读回来：5 遍里能省 2 遍。省下的只有 RMSNorm 的 ${percentText(row.savedMs / norm.savedMs)}，Notebook 的练习 2 做它。`
    default:
      return `${head}加法读两个、写一个，本来就是最少的字节：实测到了屋顶的 ${percentText(row.ofRoof)}，超过 100% 是有一部分从缓存里读。要省，只能和前后的算子合进一个 kernel（${FUSION.code} 关的融合）。`
  }
})
</script>

<template>
  <section class="hp" :aria-labelledby="titleId">
    <header class="hp__head">
      <span class="hp__eyebrow" aria-hidden="true">PROFILE</span>
      <strong :id="titleId" class="hp__title">一次前向的五处</strong>
      <span class="hp__tag">实测 · 参考记录</span>
    </header>
    <p class="hp__rules">
      列同 Notebook 里 <code>boss.profile</code> 的表，数取自<a :href="STAGE_HREF">这一关的参考记录</a>（RX 9070 XT，{{ REF.profileRoute === 'hip' ? 'HIP' : 'Triton' }} 路线；记 5 遍前向，取 GPU 时间排在中间的一遍）。屋顶按算法数的字节和次数、同一次运行测的峰值（{{ sig(profile.peak.gbps) }} GB/s、{{ sig(profile.peak.tflops) }} TFLOPS）算。
    </p>

    <div class="hp__knobs">
      <Knob label="只把这一处做到屋顶" :options="SITE_OPTIONS" v-model="site" />
    </div>

    <figure class="hp__bars" role="img" :aria-label="barLabel">
      <div class="hp__bar-row">
        <span class="hp__bar-name">原来</span>
        <span class="hp__track"><span v-for="seg in before" :key="seg.site" class="hp__seg" :class="`is-${seg.site}`" :style="{ width: seg.width }" /></span>
        <span class="hp__bar-ms">{{ msText(profile.totalMs) }}</span>
      </div>
      <div class="hp__bar-row">
        <span class="hp__bar-name">做完{{ SITE_INFO[site].short }}</span>
        <span class="hp__track">
          <span v-for="seg in after" :key="seg.site" class="hp__seg" :class="`is-${seg.site}`" :style="{ width: seg.width }" />
          <span class="hp__saved" :style="{ width: savedWidth }" />
        </span>
        <span class="hp__bar-ms">{{ msText(afterMs) }}</span>
      </div>
    </figure>
    <ul class="hp__legend" aria-label="横条的五段">
      <li v-for="s in SITES" :key="s"><span class="hp__swatch" :class="`is-${s}`" aria-hidden="true" />{{ SITE_INFO[s].short }}</li>
      <li><span class="hp__swatch is-saved" aria-hidden="true" />省下的</li>
    </ul>

    <ol class="hp__rows">
      <li v-for="item in rows" :key="item.row.site" class="hp__row" :class="{ 'is-chosen': item.row.site === site, 'is-pick': item.row.site === profile.pick }">
        <span class="hp__name">
          <strong>{{ item.info.label }}</strong>
          <span class="hp__kind">{{ KIND_TEXT[item.info.kind] }}</span>
          <span class="hp__calls">{{ item.calls }}</span>
        </span>
        <dl class="hp__nums">
          <div v-for="[name, value] in item.nums" :key="name"><dt>{{ name }}</dt><dd>{{ value }}</dd></div>
        </dl>
      </li>
    </ol>

    <p class="hp__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="hp__note">
      「最多省」是这一处的耗时减去它的屋顶；「前向最多快」是 <RichText text="$\frac{\text{一次前向的总时间}}{\text{省下以后的时间}}$。" />照公式写的三处里最多能省的是{{ SITE_INFO[profile.pick].short }}（同 Notebook 里的 <code>prof.pick</code>）。
    </p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区、一行一根横条的版式同 2-11 的 ForwardBill；五段除了颜色还用花纹区分。 */
.hp {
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

.hp__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.hp__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.hp__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.hp__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.hp__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.hp__knobs {
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

/* ---------- 两根横条：原来的前向、做完以后的前向 ---------- */

.hp__bars {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
}

.hp__bar-row {
  display: grid;
  grid-template-columns: 8.5em minmax(0, 1fr) 5.5em;
  align-items: center;
  gap: 10px;
  font-size: 13px;
}

.hp__bar-name {
  color: var(--hg-ink-2);
  overflow-wrap: anywhere;
}

.hp__bar-ms {
  font-family: var(--hg-font-mono);
  font-weight: 700;
  text-align: right;
}

.hp__track {
  display: flex;
  height: 18px;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.hp__seg,
.hp__saved {
  display: block;
  flex: none;
  height: 100%;
  transition: width 0.2s ease;
}

.hp__saved {
  box-sizing: border-box;
  border: 2px dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
}

.hp__seg.is-matmul,
.hp__swatch.is-matmul {
  background: var(--hg-group-0);
}

.hp__seg.is-attention,
.hp__swatch.is-attention {
  background: repeating-linear-gradient(90deg, var(--hg-group-1) 0 3px, var(--hg-group-1-soft) 3px 5px);
}

.hp__seg.is-rms_norm,
.hp__swatch.is-rms_norm {
  background: repeating-linear-gradient(45deg, var(--hg-amber-ink) 0 4px, var(--hg-amber) 4px 8px);
}

.hp__seg.is-silu_mul,
.hp__swatch.is-silu_mul {
  background: radial-gradient(circle, var(--hg-violet-ink) 1.5px, var(--hg-violet) 1.6px) 0 0 / 6px 6px;
}

.hp__seg.is-residual,
.hp__swatch.is-residual {
  background: repeating-linear-gradient(0deg, var(--hg-group-3) 0 3px, var(--hg-group-3-soft) 3px 5px);
}

.hp__swatch.is-saved {
  box-sizing: border-box;
  border: 2px dashed var(--hg-border-strong);
}

.hp__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 16px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  list-style: none;
}

.hp__legend li {
  display: flex;
  align-items: center;
  gap: 6px;
}

.hp__swatch {
  display: inline-block;
  width: 14px;
  height: 10px;
  border-radius: 2px;
}

/* ---------- 每一处一行 ---------- */

.hp__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.hp__row {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 3px solid var(--hg-idle);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.hp__row.is-pick {
  border-left-color: var(--hg-amber-ink);
}

.hp__row.is-chosen {
  border-color: var(--hg-accent-ink);
  border-left-width: 3px;
}

.hp__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 10px;
  font-size: 14px;
}

.hp__kind {
  padding: 0 6px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.hp__calls {
  color: var(--hg-ink-3);
  font-size: 12.5px;
}

.hp__nums {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(92px, 1fr));
  gap: 4px 10px;
  margin: 0;
}

.hp__nums dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.hp__nums dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 14px;
  font-weight: 700;
}

.hp__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}

.hp__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
  line-height: 1.6;
}

@media (prefers-reduced-motion: reduce) {
  .hp__seg,
  .hp__saved {
    transition: none;
  }
}

@media (max-width: 520px) {
  .hp {
    padding: 16px;
  }

  .hp__bar-row {
    grid-template-columns: minmax(0, 1fr) auto;
  }

  .hp__track {
    grid-column: 1 / -1;
    grid-row: 2;
  }
}
</style>
