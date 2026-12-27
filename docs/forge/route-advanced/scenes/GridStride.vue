<script setup lang="ts">
/**
 * 2-6 探索三「组数定死以后」（关卡自己的 scenes，不用登记组件）：组数不跟着 n 走，一个线程只算一个，就有元素没人算。
 *
 * route 定哪条路线，放在对应的 RouteBlock 里：HIP 每组 256 个线程、一个线程算一个元素；Triton 每个 program 算一块
 * 1024 个元素（同 Notebook）。旋钮选组数（CU 数的 1、4、16、64 倍，或者派满），开关选补没补循环。
 * 上面把数组按「一轮」切开：一轮是整个网格一次盖住的元素，画开头两轮和最后一轮；下面一条按比例画写到了多少
 * （写到的太少时至少画 2 px）。没写到的个数就是 hg.sweep 报的「有 k/n 个元素没写到」。数在 launch.ts（coverage）。
 */
import { computed, onMounted, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { useProgress } from '@course/useProgress.ts'
import { FIXED_GROUP_ELEMENTS, FIXED_MULTIPLES, N, N_EXPONENT, coverage, grouped, launchDevice, shareText, type Route } from '../launch.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const progress = useProgress()
// 存档在挂载以后才读得到：挂载之前（服务端渲染、水合）一律按本书的卡画，水合前后一致。
const mounted = ref(false)
onMounted(() => {
  mounted.value = true
})
const device = computed(() => launchDevice(mounted.value ? progress.currentDevice() : null))
const source = computed(() => {
  const d = device.value
  return d.mine ? `按你的卡算：${d.name}（${d.gfx}），${d.cus} 个 CU` : `按本书的卡算：${d.name}，${d.cus} 个 CU`
})

const FULL = 'full'
const OPTIONS = [...FIXED_MULTIPLES.map((m) => ({ value: m, label: `$\\text{CU 数} \\times ${m}$` })), { value: FULL, label: '派满' }]
const multiple = ref<number | string>(4)
const looped = ref(false)

const hip = computed(() => props.route === 'hip')
const perGroup = computed(() => FIXED_GROUP_ELEMENTS[props.route])
const unit = computed(() => (hip.value ? '组' : '个 program'))
const groups = computed(() => (multiple.value === FULL
  ? Math.ceil(N / perGroup.value)
  : Number(multiple.value) * device.value.cus))
const cov = computed(() => coverage(N, groups.value, perGroup.value, looped.value))

/** 数组按一轮切开：开头两轮、最后一轮；中间省略。 */
const rounds = computed(() => {
  const per = cov.value.perRound
  const total = Math.ceil(N / per)
  const picks = total <= 3 ? Array.from({ length: total }, (_, i) => i) : [0, 1, total - 1]
  const items: { key: string; label: string; range: string; written: boolean }[] = []
  for (const [k, i] of picks.entries()) {
    if (k > 0 && i !== picks[k - 1] + 1) items.push({ key: 'gap', label: '…', range: `中间 ${grouped(i - picks[k - 1] - 1)} 轮`, written: looped.value })
    const end = Math.min(N, (i + 1) * per)
    items.push({ key: String(i), label: `第 ${grouped(i + 1)} 轮`, range: `${grouped(i * per)}–${grouped(end - 1)}`, written: looped.value || i === 0 })
  }
  return items
})

const barWidth = computed(() => {
  const share = cov.value.written / N
  return share >= 1 ? '100%' : `max(2px, ${(share * 100).toFixed(4)}%)`
})
const barLabel = computed(() => (cov.value.missing
  ? `n 个元素里写到 ${grouped(cov.value.written)} 个，${grouped(cov.value.missing)} 个没写到`
  : 'n 个元素全部写到'))

const who = computed(() => (hip.value ? `每组 ${perGroup.value} 个线程` : `每块 ${perGroup.value} 个元素`))
const readout = computed(() => {
  const c = cov.value
  const g = `${grouped(groups.value)} ${unit.value}`
  const round = `一轮盖住 ${grouped(c.perRound)} 个元素`
  if (multiple.value === FULL) {
    return `派满：${g}，${who.value}，${round}，正好盖住 $n$。组数跟着 $n$ 走：$n$ 变大，组数也跟着变多。`
  }
  if (!looped.value) {
    const one = hip.value ? '一个线程只算一个' : '一个 program 只算一块'
    return `${g}，${who.value}：${round}，是 $n$ 的 ${shareText(c.perRound, N)}。${one}，后面 ${grouped(c.missing)} 个没人算；hg.sweep 报「有 ${c.missing}/${N} 个元素没写到」，不给它计时。`
  }
  const step = hip.value ? '一个线程算完一个' : '一个 program 算完一块'
  return `补上循环：${step}，往后跳一轮（${grouped(c.perRound)} 个）再算，最多算 ${grouped(c.rounds)} 轮，${grouped(N)} 个全部写到。`
})
</script>

<template>
  <section class="gs" :aria-labelledby="titleId">
    <header class="gs__head">
      <span class="gs__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="gs__title">组数定死以后，谁来算后面的元素</strong>
      <span class="gs__tag">示意图</span>
    </header>
    <p class="gs__rules">
      <RichText :text="`$n = 2^{${N_EXPONENT}}$，`" />{{ who }}。一轮是整个网格一次盖住的元素：<RichText :text="`$\\text{组数} \\times ${hip ? '\\text{每组线程数}' : '\\mathrm{BLOCK}'}$。`" />
    </p>

    <div class="gs__knobs">
      <Knob label="组数" :code="hip ? 'gridDim.x' : 'programs'" :options="OPTIONS" v-model="multiple" />
      <Knob label="循环" mode="switch" on="补上了" off="没补" v-model="looped" />
      <p class="gs__source">{{ source }}</p>
    </div>

    <ol class="gs__rounds" aria-label="数组按一轮切开">
      <li v-for="item in rounds" :key="item.key" class="gs__round" :class="item.written ? 'is-written' : 'is-missing'">
        <strong>{{ item.label }}</strong>
        <span>{{ item.range }}</span>
        <span class="gs__state">{{ item.written ? '写到了' : '没人算' }}</span>
      </li>
    </ol>

    <div class="gs__bar" role="img" :aria-label="barLabel">
      <span class="gs__written" :style="{ width: barWidth }" />
    </div>
    <p class="gs__scale">按比例：整条是 <RichText text="$n$，" />实色是写到的部分。</p>

    <p class="gs__readout" aria-live="polite"><RichText :text="readout" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「示意图」标签同 2-1、2-2 的场景。 */
.gs {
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

.gs__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.gs__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.gs__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.gs__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.gs__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.gs__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.gs__source {
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  overflow-wrap: anywhere;
}

/* ---------- 按一轮切开：写到的实线框浅底，没人算的红虚线 ---------- */

.gs__rounds {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.gs__round {
  display: flex;
  flex: 1 1 120px;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
  margin: 0;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  font-size: 13px;
}

.gs__round span {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  overflow-wrap: anywhere;
}

.gs__round.is-written {
  background: var(--hg-accent-soft);
}

.gs__round.is-missing {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.gs__round .gs__state {
  font-family: var(--hg-font-body);
  font-weight: 700;
}

.gs__round.is-written .gs__state {
  color: var(--hg-accent-ink);
}

.gs__round.is-missing .gs__state {
  color: var(--hg-error-ink);
}

/* ---------- 按比例的一条 ---------- */

.gs__bar {
  height: 16px;
  overflow: hidden;
  border: var(--hg-border-width) dashed var(--hg-error);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-error-soft);
}

.gs__written {
  display: block;
  height: 100%;
  background: var(--hg-accent);
}

.gs__scale {
  margin: -8px 0 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.gs__readout {
  min-height: 1.6em;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}
</style>
