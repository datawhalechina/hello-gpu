<script setup lang="ts">
/**
 * 试炼场 Boss 探索二「计数器作证」（关卡自己的 scenes，不用登记组件）：对应 Notebook 动手第二段的 task.evidence()。
 *
 * 旋钮一选看哪一版（模型里照公式写的 6 个算子、读两遍 x 的起点、torch 的融合版），列出它每次调用启动的 kernel 和按算法
 * 读写的字节（boss.ts 的 implTraffic，同 hg.traffic），和这一关参考记录里 task.evidence() 的读数（reference.data.ts；Notebook
 * 动手只读模型的写法和融合版）；旋钮二选功耗模式，看三个计数器各读不读得出（COUNTER_FACTS），能给哪一句结论作证。
 */
import { computed, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { archiveHref } from '@course/labArchive.ts'
import { stageById } from '@course/outline.ts'
import { ratioText, trafficBytes } from '../../../forge/fusion/fusion.ts'
import {
  COUNTERS_ENTRY, COUNTERS_LISTED, COUNTER_CALLS, COUNTER_FACTS, EVIDENCE_COUNTERS, X_SHAPE, implTraffic,
  type Counter, type CounterStatus, type Impl, type PowerMode,
} from '../boss.ts'
import { data as REF } from '../reference.data.ts'
import type { CounterCell } from '../reference.ts'

const titleId = `${useId()}-title`
const COUNTERS = stageById('trial-counters-trace')
const COUNTERS_HREF = withBase(archiveHref(COUNTERS_ENTRY))
const STAGE_HREF = withBase(archiveHref(REF.entries[REF.profileRoute]))

const IMPL_OPTIONS = [
  { value: 'model', label: '模型里的写法' },
  { value: 'start', label: '读两遍 `x` 的起点' },
  { value: 'torch', label: 'torch 的融合版' },
]
const MODE_OPTIONS = [
  { value: 'auto', label: 'auto' },
  { value: 'profile_standard', label: 'profile_standard' },
]
const impl = ref<Impl>('model')
const mode = ref<PowerMode>('auto')

const traffic = computed(() => implTraffic(impl.value))
const ratio = computed(() => traffic.value.total / traffic.value.least)
const cached = computed(() => traffic.value.kernels.reduce((sum, k) => sum + k.maybeCached, 0))

/** 计数器是什么（同 trialboss._COUNTER_NOTES）。 */
const COUNTER_NOTE: Readonly<Record<Counter, string>> = {
  SQ_WAVES_sum: '发出的 wave 数',
  FETCH_SIZE: '从显存读进来的 KB',
  WRITE_SIZE: '写回显存的 KB',
}

const STATUS_TEXT: Readonly<Record<CounterStatus, string>> = {
  read: '读得出：auto 下就读得出，和按启动配置算的一样（3-3 和这一关的参考记录）',
  zero: '读出来是 0：auto 下这一块的计数器时钟关着，标「没测到」',
  missing: `列不出：rocprofv3 在 gfx1201 上列出的 ${COUNTERS_LISTED} 个计数器里没有它，表里写「没读出来」`,
  pending: '[待实测]：参考记录都是在 auto 下读的（切换功耗模式要管理员权限，参考机器上没有）',
}

const CELL_TEXT = (cell: CounterCell) => (cell.status === 'read' ? cell.text : cell.status === 'zero' ? '0（没测到）' : '没读出来')
/** 参考记录里这一版的读数：Notebook 动手只给模型的写法和 torch 的融合版读计数器。 */
const measured = computed(() => {
  if (impl.value === 'start') return 'Notebook 的动手部分没给起点读计数器：它是一个 kernel，字节按算法数。'
  const r = REF.counters[impl.value]
  return `参考记录里读到：每次调用 ${r.kernels} 个 kernel，SQ_WAVES_sum ${r.waves}；FETCH_SIZE ${CELL_TEXT(r.fetch)}，WRITE_SIZE ${CELL_TEXT(r.write)}。`
})

const counters = computed(() => EVIDENCE_COUNTERS.map((counter) => {
  const status = COUNTER_FACTS[counter][mode.value]
  return { counter, note: COUNTER_NOTE[counter], status, text: STATUS_TEXT[status] }
}))

const sum = computed(() => {
  const t = traffic.value
  const kernels = `每次调用 ${t.kernels.length} 个 kernel，按算法读写 ${trafficBytes(t.total)}，是最少要搬的 ${ratioText(ratio.value)} 倍`
  if (!cached.value) return `${kernels}。`
  return `${kernels}；第二遍读 \`x\` 落在缓存里时，从显存搬的只剩 ${trafficBytes(t.total - cached.value)}（${ratioText((t.total - cached.value) / t.least)} 倍）。`
})

/** 一份激活（x 那么大）的字节：读到这么多的 kernel，是把整块数据过了一遍。 */
const X_BYTES = 4 * X_SHAPE.rows * X_SHAPE.cols

const readout = computed(() => {
  const all = traffic.value.kernels
  const whole = all.filter((k) => k.read >= X_BYTES).length
  const kernels = all.length > 1
    ? `kernel 数和 wave 数作证：rocprofv3 按 kernel 名认出每次调用依次启动 ${all.length} 个 kernel，每个都发出一批 wave，其中 ${whole} 个把整块数据过一遍。`
    : '计数器只看到 1 个 kernel：一次调用里搬几遍，要看字节。'
  if (mode.value === 'auto') {
    return `${kernels}字节的一半读不出来：FETCH_SIZE 是 0，WRITE_SIZE 列不出。只能按算法数，再拿计时核对（探索三、挑战里的对比表）。`
  }
  return `${kernels}profile_standard 下 FETCH_SIZE 有读数 [待实测]，它数的是 L2 往外发的读请求：落在 L2 里的不算，可能比按算法数的少。WRITE_SIZE 照样列不出，写回的字节只能按算法数。`
})
</script>

<template>
  <section class="cw" :aria-labelledby="titleId">
    <header class="cw__head">
      <span class="cw__eyebrow" aria-hidden="true">COUNTERS</span>
      <strong :id="titleId" class="cw__title">计数器能作证什么</strong>
      <span class="cw__tag">字节按算法数 · 读数：参考记录</span>
    </header>
    <p class="cw__rules">
      数据是模型里一层的激活 {{ X_SHAPE.rows }} × {{ X_SHAPE.cols }}（FP32）。<code>task.evidence()</code> 给每一版另起一个进程，热身 1 次、再调用 {{ COUNTER_CALLS }} 次，读三个计数器。读数取自<a :href="STAGE_HREF">这一关的参考记录</a>（RX 9070 XT，功耗模式 auto）；gfx1201 上列得出哪些计数器，看 <a :href="COUNTERS_HREF">{{ COUNTERS.code }} 关的参考记录</a>。
    </p>

    <div class="cw__knobs">
      <Knob label="看哪一版" :options="IMPL_OPTIONS" v-model="impl" />
      <Knob label="功耗模式" :options="MODE_OPTIONS" v-model="mode" />
    </div>

    <ol class="cw__kernels" aria-label="每次调用启动的 kernel">
      <li v-for="(k, i) in traffic.kernels" :key="i" class="cw__kernel">
        <span class="cw__index" aria-hidden="true">{{ i + 1 }}</span>
        <code class="cw__code">{{ k.code }}</code>
        <span class="cw__op"><RichText :text="k.op" /></span>
        <span class="cw__bytes">读 {{ trafficBytes(k.read) }} · 写 {{ trafficBytes(k.write) }}</span>
      </li>
    </ol>
    <p class="cw__sum" aria-live="polite"><RichText :text="sum" /></p>
    <p class="cw__sum" aria-live="polite">{{ measured }}</p>

    <dl class="cw__counters">
      <div v-for="c in counters" :key="c.counter" class="cw__counter" :class="`is-${c.status}`">
        <dt><code>{{ c.counter }}</code><span>{{ c.note }}</span></dt>
        <dd>{{ c.text }}</dd>
      </div>
    </dl>

    <p class="cw__readout" aria-live="polite">{{ readout }}</p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、旋钮区同探索一；读得出的计数器用强调色，读不出的用错误色，[待实测] 用虚线。 */
.cw {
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

.cw__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.cw__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.cw__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.cw__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.cw__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.cw__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.cw__kernels {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.cw__kernel {
  display: grid;
  grid-template-columns: 1.6em minmax(0, 1.4fr) minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 2px 10px;
  padding: 6px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 13.5px;
}

.cw__index {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
}

.cw__code {
  overflow-wrap: anywhere;
}

.cw__op {
  color: var(--hg-ink-2);
  overflow-wrap: anywhere;
}

.cw__bytes {
  font-family: var(--hg-font-mono);
  white-space: nowrap;
}

.cw__sum {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
}

.cw__counters {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 8px;
  margin: 0;
}

.cw__counter {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 3px solid var(--hg-idle);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.cw__counter.is-read {
  border-left-color: var(--hg-accent-ink);
}

.cw__counter.is-zero,
.cw__counter.is-missing {
  border-left-color: var(--hg-error);
}

.cw__counter.is-pending {
  border-style: dashed;
  border-left-style: dashed;
}

.cw__counter dt {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  font-size: 14px;
  font-weight: 600;
}

.cw__counter dt span {
  color: var(--hg-ink-2);
  font-size: 12.5px;
  font-weight: 400;
}

.cw__counter dd {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13.5px;
  line-height: 1.55;
}

.cw__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
  line-height: 1.65;
  overflow-wrap: anywhere;
}

@media (max-width: 520px) {
  .cw {
    padding: 16px;
  }

  .cw__kernel {
    grid-template-columns: 1.6em minmax(0, 1fr);
  }

  .cw__op,
  .cw__bytes {
    grid-column: 2;
  }
}
</style>
