<script setup lang="ts">
/**
 * 2-8 探索三「每组只交一个数」（关卡自己的 scenes，不用登记组件）：Notebook 用 hg.rounds 记的五轮，一轮一行。
 * route 定哪条路线，放在对应的 RouteBlock 里：HIP 一组 256 个线程，Triton 一个 program 一块 1024 个。
 * 旋钮一选「记到第几轮」，像 rounds.add 那样一轮轮加进来，最新的一轮在下面解读；旋钮二改 fixed 那一轮的组数是 CU 数的几倍。
 * 每行按代码数：第一阶段派几组、一组读几个数、源码里 out[0] 上的原子加、partial 有几个；横条是排队的原子加（斜线）或
 * 交给第二阶段的 partial（实色），横轴取对数，从 1 到 n。耗时和带宽要在真卡上量，这里只给读一遍 x 最快多久：
 * 峰值同 2-4（usePeak：你的卡 → 档案馆 → 标称，标称时标「示意」）。CU 数同 2-6：导入了 RDNA 2 起的卡就按你的卡。
 * 数在 reduction.ts（roundPlan）；住没住满用 2-6 的 launchShape、fillOf（只看 wave 的名额）。
 */
import { computed, onMounted, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { stageById } from '@course/outline.ts'
import { useProgress } from '@course/useProgress.ts'
import { msText, percentText, powerText, sig } from '../../roofline/roofline.ts'
import { usePeak } from '../../roofline/scenes/usePeak.ts'
import { bytesText } from '../../trusted-timing/timing.ts'
import { TRITON_NUM_WARPS } from '../../first-real-kernel/kernel.ts'
import { fillOf, launchDevice, launchShape, type LaunchConfig, type Route } from '../../route-advanced/launch.ts'
import {
  FIXED_MULTIPLES, FIXED_MULTIPLE_DEFAULT, GROUP_ELEMENTS, N, N_EXPONENT, ROUNDS, X_BYTES, countUnit, firstStageShare,
  partialBytes, roundPlan, secondStageShare, type RoundName,
} from '../reduction.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const ROUTE = stageById('forge-route-advanced')
const ROOF = stageById('forge-roofline')
const BIG = powerText(N_EXPONENT)
const X_MIB = X_BYTES / 2 ** 20
const LOG_N = Math.log10(N)

const progress = useProgress()
// 存档在挂载以后才读得到：挂载之前（服务端渲染、水合）一律按本书的卡、参考峰值画，水合前后一致。
const mounted = ref(false)
onMounted(() => {
  mounted.value = true
})
const device = computed(() => launchDevice(mounted.value ? progress.currentDevice() : null))
const { peak } = usePeak()

const ROUND_TEXT: Readonly<Record<RoundName, string>> = {
  atomic: '每个元素原子加到 out[0]',
  block: '组里先合成一个数，每组原子加一次',
  two_stage: '每组写一格 partial，第二个 kernel 合',
  fixed: '组数定死，一组读好多个数',
  torch: 'torch 的 x.sum()，拿来作参照',
}
const OPTIONS = ROUNDS.map((name, k) => ({ value: name, label: `${k + 1} ${name}` }))
// 默认记到 two_stage：派满组的两阶段能跑但不好（03 第 1 节），往后记 fixed 看组数定死的样子。
const upto = ref<RoundName>('two_stage')
const multiple = ref<number>(FIXED_MULTIPLE_DEFAULT)
const MULTIPLE_OPTIONS = FIXED_MULTIPLES.map((m) => ({ value: m, label: `$\\text{CU} \\times ${m}$` }))
const uptoIndex = computed(() => ROUNDS.indexOf(upto.value))
const fixedOn = computed(() => uptoIndex.value >= ROUNDS.indexOf('fixed'))

const hip = computed(() => props.route === 'hip')
const UNIT = computed(() => (hip.value ? '组' : '个 program'))

/** 个数带单位；torch 那一轮不数，写 —。 */
function count(value: number | null, unit: string): string {
  return value === null ? '—' : countUnit(value, unit)
}

/** 横条：原子加在排队就画原子加，交给第二阶段的就画 partial；对数横轴，1 到 n。 */
function barOf(atomics: number | null, partials: number | null): { kind: 'queue' | 'partial'; width: string; text: string } | null {
  const queue = (atomics ?? 0) > 0
  const value = queue ? atomics : partials
  if (!value) return null
  const width = `${Math.max((Math.log10(value) / LOG_N) * 100, 2).toFixed(1)}%`
  return queue
    ? { kind: 'queue', width, text: `排队的原子加 ${count(value, '次')}` }
    : { kind: 'partial', width, text: `交给第二阶段 ${count(value, '个')}` }
}

const rows = computed(() => ROUNDS.slice(0, uptoIndex.value + 1).map((name, k) => {
  const plan = roundPlan(name, props.route, device.value.cus, multiple.value)
  return {
    name,
    k: k + 1,
    text: ROUND_TEXT[name],
    plan,
    bar: barOf(plan.atomics, plan.partials),
    latest: k === uptoIndex.value,
  }
}))

/** fixed 那一轮的组住进 CU 的样子（2-6 的算法，只看 wave 的名额）。 */
const fixedFill = computed(() => {
  const plan = roundPlan('fixed', props.route, device.value.cus, multiple.value)
  const groups = plan.groups as number
  const config: LaunchConfig = hip.value
    ? { block: GROUP_ELEMENTS.hip, groups }
    : { BLOCK: GROUP_ELEMENTS.triton, num_warps: TRITON_NUM_WARPS, programs: groups }
  const shape = launchShape(config, N, device.value.cus, device.value.wave)
  return { shape, fill: fillOf(shape, device.value.cus) }
})

const fastest = computed(() => msText((X_BYTES / (peak.value.gbps * 1e9)) * 1000))
const source = computed(() => {
  const p = peak.value
  if (p.source === 'card') return `按你的卡算：hg.peak() 测的 ${sig(p.gbps)} GB/s`
  if (p.source === 'archive') return `按实验档案馆里 ${ROOF.code} 关的记录算：${p.device}，${sig(p.gbps)} GB/s`
  return `按 ${p.device} 的标称带宽算（示意）：${sig(p.gbps)} GB/s`
})
const cards = computed(() => {
  const d = device.value
  return d.mine ? `CU 数按你的卡：${d.name}，${d.cus} 个` : `CU 数按本书的卡：${d.name}，${d.cus} 个`
})

const readout = computed(() => {
  const name = upto.value
  const plan = roundPlan(name, props.route, device.value.cus, multiple.value)
  const per = GROUP_ELEMENTS[props.route]
  if (name === 'atomic') {
    return `第 1 轮：每个元素一次原子加，源码里 ${count(plan.atomics, '次')}，都排在 out[0] 上。Notebook 表里看 atomic 的「带宽 GB/s」：离峰值差多少？`
  }
  if (name === 'block') {
    const who = hip.value ? `每组 ${per} 个线程` : `每个 program 管 ${per} 个数，`
    return `第 2 轮：${who}先合成一个数，再原子加一次。out[0] 上的原子加从 ${count(N, '次')}少到 ${count(plan.atomics, '次')}，是原来的 1/${per}。看「比上一轮快」那一列。`
  }
  if (name === 'two_stage') {
    const share = secondStageShare(props.route, plan.partials as number)
    const who = hip.value ? `那一组 ${per} 个线程，一个要读 ${count(share, '个')}` : `那个 program 要读 ${count(share, '块')}`
    return `第 3 轮：不再原子加，每组各写一格 partial，一共 ${count(plan.groups, UNIT.value)}。第二个 kernel 只派一组，把这 ${count(plan.partials, '个')}合成一个：${who}，这时只有一个 CU 在干活。`
  }
  if (name === 'fixed') {
    const cus = device.value.cus
    const first = firstStageShare(props.route, plan) as number
    const second = secondStageShare(props.route, plan.partials as number)
    const work = hip.value ? `一个线程先在寄存器里加 ${count(first, '个数')}` : `一个 program 读 ${count(first, '块')}`
    const tail = hip.value ? `第二阶段一个线程读 ${count(second, '个')}` : `第二阶段读 ${count(second, '块')}`
    const { shape, fill } = fixedFill.value
    const crowd = shape.perCu > fill.resident ? `，同时住得下 ${sig(fill.resident)} 个` : ''
    const full = fill.ratio >= 1 ? '住满了' : `住了 ${percentText(fill.ratio)}`
    return `第 4 轮：$${cus} \\text{ 个 CU} \\times ${multiple.value} = \\text{${count(plan.groups, UNIT.value)}}$，${work}。partial 只剩 ${count(plan.partials, '个')}，${tail}。每个 CU 分到 ${sig(shape.perCu)} 个 wave（$\\text{${count(shape.groups, UNIT.value)}} \\times ${shape.waves} \\text{ 个} / ${cus}$）${crowd}：${full}（${ROUTE.code} 的算法）。`
  }
  return `第 5 轮：torch 的 x.sum() 也只读一遍 \`x\`，Notebook 拿它当参照。fixed 比 two_stage 快几倍？离 torch 还差多少？`
})
</script>

<template>
  <section class="rb" :aria-labelledby="titleId">
    <header class="rb__head">
      <span class="rb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="rb__title">逐轮记录本：五轮各怎么合</strong>
      <span class="rb__tag">按代码统计</span>
    </header>
    <p class="rb__rules">
      <code>x</code> 是 <RichText :text="BIG" /> 个 FP32，{{ X_MIB }} MiB。五轮都只读一遍 <code>x</code>，最快多久都一样：{{ fastest }}。Notebook 表里每一轮离它多远，就是怎么合的代价。
    </p>

    <div class="rb__knobs">
      <Knob label="记到第几轮" code="rounds.add" :options="OPTIONS" v-model="upto" />
      <Knob label="fixed 的组数" code="groups" :options="MULTIPLE_OPTIONS" :disabled="!fixedOn" v-model="multiple" />
      <p class="rb__source">
        <span>{{ source }}</span>
        <span>{{ cards }}</span>
      </p>
    </div>

    <ol class="rb__rows" :aria-label="`记到第 ${uptoIndex + 1} 轮`">
      <li v-for="row in rows" :key="row.name" class="rb__row" :class="{ 'is-latest': row.latest }">
        <p class="rb__name">
          <span class="rb__k">{{ row.k }}</span>
          <strong translate="no">{{ row.name }}</strong>
          <span>{{ row.text }}</span>
        </p>
        <dl v-if="row.plan.groups !== null" class="rb__stats">
          <div>
            <dt>第一阶段</dt>
            <dd>{{ count(row.plan.groups, UNIT) }}</dd>
          </div>
          <div>
            <dt>一组读</dt>
            <dd>{{ count(row.plan.perGroup, '个数') }}</dd>
          </div>
          <div>
            <dt>out[0] 上的原子加</dt>
            <dd>{{ row.plan.atomics ? count(row.plan.atomics, '次') : '0' }}</dd>
          </div>
          <div>
            <dt>partial</dt>
            <dd>{{ row.plan.partials ? `${count(row.plan.partials, '个')} · ${bytesText(partialBytes(row.plan))}` : '0' }}</dd>
          </div>
        </dl>
        <p v-else class="rb__torch">PyTorch 自己的写法，这几项不数。</p>
        <p v-if="row.bar" class="rb__track">
          <span class="rb__fill" :class="`is-${row.bar.kind}`" :style="{ width: row.bar.width }" aria-hidden="true" />
          <span class="rb__bar-text">{{ row.bar.text }}</span>
        </p>
      </li>
    </ol>

    <p class="rb__readout" aria-live="polite"><RichText :text="readout" /></p>
    <p class="rb__note">横条的横轴取对数，从 1 到 {{ count(N, '个') }}：斜线是排在 out[0] 上的原子加，实色是交给第二阶段的 partial。partial 的字节算写一遍、读一遍。耗时和带宽在 Notebook 里测。</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同 2-7 的场景。 */
.rb {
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

.rb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.rb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.rb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.rb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.rb__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.rb__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.rb__source {
  display: flex;
  flex-direction: column;
  gap: 2px;
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  overflow-wrap: anywhere;
}

/* ---------- 一轮一行 ---------- */

.rb__rows {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.rb__row {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: 2px solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.rb__row.is-latest {
  border-color: var(--hg-accent);
}

.rb__name {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  margin: 0;
  font-size: 14px;
}

.rb__k {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 20px;
  height: 20px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.rb__name strong {
  font-family: var(--hg-font-mono);
  font-size: 14px;
}

.rb__name span:last-child {
  color: var(--hg-ink-2);
}

.rb__stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 6px;
  margin: 0;
}

.rb__stats div {
  min-width: 0;
  padding: 4px 8px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.rb__stats dt {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.rb__stats dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.rb__torch {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.rb__track {
  position: relative;
  display: flex;
  align-items: center;
  height: 20px;
  margin: 0;
  overflow: hidden;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
}

.rb__fill {
  display: block;
  flex: none;
  height: 100%;
}

.rb__fill.is-queue {
  background: repeating-linear-gradient(45deg, var(--hg-error) 0 4px, var(--hg-error-soft) 4px 8px);
}

.rb__fill.is-partial {
  background: var(--hg-violet);
  opacity: 0.55;
}

.rb__bar-text {
  position: absolute;
  left: 8px;
  padding: 0 4px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font-size: 12px;
  white-space: nowrap;
}

.rb__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.rb__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 640px) {
  .rb {
    padding: 16px;
  }

  .rb__stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}
</style>
