<script setup lang="ts">
/**
 * 2-6 探索二「每组多大」和挑战「组数只等于 CU 数」（关卡自己的 scenes，不用登记组件）：派出去的 wave 住进一个 CU 的样子。
 *
 * route 定哪条路线，放在对应的 RouteBlock 里。mode = full（探索二）：派满组，HIP 换 block，Triton 换 BLOCK 和 num_warps，
 * 选项同 Notebook「每组多大」那一遍 hg.sweep。mode = fixed（挑战）：组数是 CU 数的 1 倍（★3 的 one）或 4 倍（★2 的 four），
 * 再换每组的配置。
 * 一格是一个 CU 里一个 wave 的名额：一行是一条 SIMD，住着的 wave 按组上色，一组的 wave 轮流分到各条 SIMD 上（示意，
 * 真卡上住进哪条由硬件定）。下面列出 hg.sweep 表里的那几列，和住了几成。数在 launch.ts（launchShape、fillOf），
 * 住得下几组用新手村模拟器的占用率规则，只看 wave 的名额。导入了 RDNA 2 起的卡的 GPU 卡片时按你的卡的 CU 数算。
 */
import { computed, onMounted, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { useProgress } from '@course/useProgress.ts'
import { TRITON_NUM_WARPS } from '../../first-real-kernel/kernel.ts'
import {
  CHALLENGE_MULTIPLES, HIP_BLOCKS, HIP_BLOCK_DEFAULT, N, N_EXPONENT, SIMDS_PER_CU, SLOTS_PER_CU, SLOTS_PER_SIMD,
  TRITON_BLOCKS, TRITON_BLOCK_DEFAULT, TRITON_WARPS, TUNE_WARPS, countOf, fillOf, grouped, launchDevice, launchShape,
  shareText, type LaunchConfig, type Route,
} from '../launch.ts'

const props = withDefaults(defineProps<{ route: Route; mode?: 'full' | 'fixed' }>(), { mode: 'full' })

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
  const who = d.mine ? `按你的卡算：${d.name}（${d.gfx}）` : `按本书的卡算：${d.name}`
  return `${who}，${d.cus} 个 CU，wave ${d.wave}`
})

const fixed = computed(() => props.mode === 'fixed')
const block = ref<number>(HIP_BLOCK_DEFAULT)
const BLOCK = ref<number>(TRITON_BLOCK_DEFAULT)
const warps = ref<number>(TRITON_NUM_WARPS)
const multiple = ref<number>(CHALLENGE_MULTIPLES[0])
const warpOptions = computed(() => [...(fixed.value ? TUNE_WARPS : TRITON_WARPS)])
const multipleOptions = CHALLENGE_MULTIPLES.map((m) => ({ value: m, label: m === 1 ? '1 组（one）' : `${m} 组（four）` }))

const groups = computed(() => (fixed.value ? multiple.value * device.value.cus : undefined))
const config = computed<LaunchConfig>(() => (props.route === 'hip'
  ? { block: block.value, groups: groups.value }
  : { BLOCK: BLOCK.value, num_warps: warps.value, programs: groups.value }))
const shape = computed(() => launchShape(config.value, N, device.value.cus, device.value.wave))
const fill = computed(() => fillOf(shape.value, device.value.cus))

/** 一个 CU 的名额：一行一条 SIMD；第 j 个住着的 wave 坐第 j % SIMD 数 行。 */
const rows = computed(() => {
  const resident = Math.floor(fill.value.resident)
  const waves = shape.value.waves
  return Array.from({ length: SIMDS_PER_CU }, (_, row) => Array.from({ length: SLOTS_PER_SIMD }, (_, slot) => {
    const j = slot * SIMDS_PER_CU + row
    return j < resident ? { group: Math.floor(j / waves) % 6 } : null
  }))
})
const cuLabel = computed(() => {
  const resident = Math.floor(fill.value.resident)
  const groupsIn = Math.ceil(resident / shape.value.waves)
  return `一个 CU：${SIMDS_PER_CU} 条 SIMD，每条最多住 ${SLOTS_PER_SIMD} 个 wave。住着 ${resident} 个 wave（${groupsIn} 组），空着 ${SLOTS_PER_CU - resident} 个。`
})

const stats = computed(() => [
  { name: '组数', value: grouped(shape.value.groups) },
  { name: '每组线程', value: grouped(shape.value.threads) },
  { name: '每组 wave', value: grouped(shape.value.waves) },
  { name: '每个 CU 分到的 wave', value: countOf(shape.value.perCu) },
  { name: '每个线程算几个', value: countOf(shape.value.perThread) },
  { name: '一个 CU 同时住着', value: `${countOf(fill.value.resident)} / ${SLOTS_PER_CU}` },
])

const readout = computed(() => {
  const s = shape.value
  const f = fill.value
  const perCu = SLOTS_PER_CU
  if (!fixed.value) {
    const head = `一共派出 ${grouped(s.total)} 个 wave，是整张卡同时住得下的 ${countOf(f.times)} 倍：一个 CU 住满 ${f.groupsAtOnce} 组，做完的走，后面的补进来。`
    if (props.route === 'hip') return `${head}一个线程算一个元素；组越小，要派的组越多。`
    if (s.perThread < 1) return `${head}一个 program ${s.threads} 个线程，只有 ${BLOCK.value} 个元素：线程比元素多，多出来的分不到自己的元素。`
    if (s.perThread >= 32) return `${head}每个线程算 ${countOf(s.perThread)} 个元素：读进来的 a、b 都放在寄存器里，用得多了，真卡上住得更少（示意图不算寄存器）。`
    return `${head}每个线程算 ${countOf(s.perThread)} 个元素。`
  }
  const tail = `每个线程要算 ${countOf(s.perThread)} 个元素。`
  if (f.times > 1) return `每个 CU 派 ${multiple.value} 组，一次只住得下 ${f.groupsAtOnce} 组：住满了，剩下的组排队，等前面的做完。${tail}`
  if (f.ratio >= 1) return `每个 CU $${multiple.value} \\text{ 组} \\times ${s.waves} \\text{ 个 wave} = \\text{${countOf(f.resident)} 个}$，正好住满。${tail}`
  return `每个 CU $${multiple.value} \\text{ 组} \\times ${s.waves} \\text{ 个 wave}$，只住了 ${countOf(f.resident)} 个，占 ${shareText(f.resident, perCu)}：空着的位置，一个 wave 等数据时没人顶上。${tail}`
})
</script>

<template>
  <section class="wf" :data-mode="mode" :aria-labelledby="titleId">
    <header class="wf__head">
      <span class="wf__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="wf__title">{{ fixed ? '组数定死：一个 CU 住得满吗' : '派满组：一个 CU 住着几组' }}</strong>
      <span class="wf__tag">示意图</span>
    </header>
    <p class="wf__rules">
      <RichText :text="`$n = 2^{${N_EXPONENT}}$`" />（{{ grouped(N) }} 个元素）。一格是一个 wave 的名额，一行是一条 SIMD，按每条最多住 {{ SLOTS_PER_SIMD }} 个算；只看 wave 的名额，寄存器、LDS 也会让它住得更少。
    </p>

    <div class="wf__knobs">
      <Knob v-if="fixed" label="每个 CU 派几组" :options="multipleOptions" v-model="multiple" />
      <Knob v-if="route === 'hip'" label="每组线程数" code="block" :options="[...HIP_BLOCKS]" v-model="block" />
      <template v-else>
        <Knob label="每块元素数" code="BLOCK" :options="[...TRITON_BLOCKS]" v-model="BLOCK" />
        <Knob label="每个 program 几个 wave" code="num_warps" :options="warpOptions" v-model="warps" />
      </template>
      <p class="wf__source"><RichText :text="source" /></p>
    </div>

    <div class="wf__cu" role="img" :aria-label="cuLabel">
      <div v-for="(row, r) in rows" :key="r" class="wf__simd">
        <span class="wf__simd-name" aria-hidden="true">SIMD {{ r }}</span>
        <span class="wf__slots">
          <span
            v-for="(cell, c) in row"
            :key="c"
            class="wf__slot"
            :class="cell ? `is-g${cell.group}` : 'is-empty'"
          />
        </span>
      </div>
    </div>

    <dl class="wf__stats">
      <div v-for="item in stats" :key="item.name">
        <dt>{{ item.name }}</dt>
        <dd>{{ item.value }}</dd>
      </div>
    </dl>

    <p class="wf__readout" aria-live="polite"><RichText :text="readout" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「示意图」标签同 2-1、2-2 的场景。 */
.wf {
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

.wf__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.wf__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.wf__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.wf__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.wf__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.wf__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.wf__source {
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  overflow-wrap: anywhere;
}

/* ---------- 一个 CU：一行一条 SIMD，一格一个 wave 的位置 ---------- */

.wf__cu {
  display: flex;
  flex-direction: column;
  gap: 6px;
  align-self: flex-start;
  max-width: 100%;
  padding: 12px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.wf__simd {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 10px;
}

.wf__simd-name {
  width: 4.2em;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

/* 一条 SIMD 的名额排成一行不折：窄屏放不下时，SIMD 的名字挪到上面一行。 */
.wf__slots {
  display: flex;
  flex-wrap: nowrap;
  gap: 3px;
}

.wf__slot {
  display: block;
  flex: none;
  width: 13px;
  height: 22px;
  border-radius: 3px;
}

.wf__slot.is-empty {
  border: var(--hg-border-width) dashed var(--hg-border-strong);
}

.wf__slot.is-g0 { background: var(--hg-group-0); }
.wf__slot.is-g1 { background: var(--hg-group-1); }
.wf__slot.is-g2 { background: var(--hg-group-2); }
.wf__slot.is-g3 { background: var(--hg-group-3); }
.wf__slot.is-g4 { background: var(--hg-group-4); }
.wf__slot.is-g5 { background: var(--hg-group-5); }

/* 375px 宽：16 格 × 12px 加间隔约 220px，放得进卡片。 */
@media (max-width: 480px) {
  .wf__cu {
    padding: 10px;
  }

  .wf__slots {
    gap: 2px;
  }

  .wf__slot {
    width: 12px;
  }
}

/* ---------- hg.sweep 表里的那几列 ---------- */

.wf__stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
}

@media (max-width: 640px) {
  .wf__stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

.wf__stats div {
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
}

.wf__stats dt {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.wf__stats dd {
  margin: 2px 0 0;
  font-family: var(--hg-font-mono);
  font-size: 16px;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

.wf__readout {
  min-height: 1.6em;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}
</style>
