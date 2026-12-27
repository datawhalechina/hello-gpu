<script setup lang="ts">
/**
 * 1-9 的两段实验台（关卡自己的 scenes，不用登记组件）：flip 工作单写死，派 1 组 64 个线程（两支并行小队）。
 *
 * - watch（探索一）：同步写在放和取之间，两支小队左右并排同时把数放上货架，在同步闸门撞线等齐（2/2）后再同时交叉取对面；
 * - move（探索二）：旋钮把同步挪到放之前，或者删掉。一换就重跑并定位到冲突段，直观看见没有同步闸门时小队 0 跨区取走空的右半区。
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import { buildRequest } from '@kit/sandbox/run.ts'
import { codeLines } from '@kit/sandbox/template.ts'
import { buildBlockTimeline } from '@kit/wave-view/swimlane.ts'
import RichText from '@kit/RichText.vue'
import { createSimClient, type SimClient } from '@sim/client.ts'
import type { RunResult } from '@sim/lockstep.ts'
import type { Lang } from '@sim/syntax/ast.ts'
import { useProgress } from '@course/useProgress.ts'
import ShelfBoard from './ShelfBoard.vue'
import {
  DEFAULT_WAIT, LAB_ARGS, LAB_LAUNCH, SHELF, WAITS, WAVE, flipLaunchLine, labCode, labText, raceText, shelfRaces,
  type WaitAt,
} from '../challenge.ts'

const props = defineProps<{
  /** watch：探索一，并排一步一步看；move：探索二，挪同步 */
  variant: 'watch' | 'move'
}>()

const progress = useProgress()
const titleId = `${useId()}-title`
const isMove = props.variant === 'move'
const WAIT_OPTIONS = [...WAITS]
const EXT: Record<Lang, string> = { hip: 'hip', python: 'py' }

const wait = ref<WaitAt>(DEFAULT_WAIT)
const mounted = ref(false)
const lang = computed<Lang>(() => (mounted.value ? progress.state.prefs.lang : 'hip'))

const run = shallowRef<{ wait: WaitAt; lang: Lang; result: RunResult } | null>(null)
const problem = ref('')
/** 当前同步段下标：探索一从第 0 段开始看；探索二挪了同步直接定位到冲突段或看全貌 */
const epoch = ref(0)
let client: SimClient | null = null

async function simulate(mode: 'init' | 'knob' | 'keep') {
  if (!client) return
  const l = lang.value
  const w = wait.value
  try {
    const code = labCode(w, l)
    const result = await client.run(buildRequest(code, l, LAB_LAUNCH, LAB_ARGS))
    run.value = { wait: w, lang: l, result }
    const tl = buildBlockTimeline(result, LAB_LAUNCH, 0, { source: code, shelfSize: SHELF, mode: 'flip' })
    if (mode === 'init') {
      epoch.value = isMove ? -1 : 0
    } else if (mode === 'knob') {
      const raceIdx = tl.findIndex((ep) => ep.raceNote)
      epoch.value = raceIdx >= 0 ? raceIdx : -1
    } else if (epoch.value >= tl.length) {
      epoch.value = Math.max(0, tl.length - 1)
    }
    problem.value = ''
  } catch (err) {
    if ((err as Error).name !== 'AbortError') problem.value = `实验没跑起来：${(err as Error).message}。刷新页面再试一次。`
  }
}

watch(wait, () => simulate('knob'))
watch(lang, () => simulate('keep'))

onMounted(() => {
  mounted.value = true
  client = createSimClient()
  simulate('init')
})

onBeforeUnmount(() => client?.dispose())

const result = computed(() => {
  const r = run.value
  return r && r.wait === wait.value && r.lang === lang.value && r.result.ok ? r.result : null
})
const source = computed(() => labCode(wait.value, lang.value))
const epochs = computed(() => (result.value
  ? buildBlockTimeline(result.value, LAB_LAUNCH, 0, { source: source.value, shelfSize: SHELF, mode: 'flip' })
  : []))
const curEpoch = computed(() => (epoch.value >= 0 ? epochs.value[epoch.value] ?? null : null))

const lines = computed(() => codeLines({ source: source.value, ranges: [] }, lang.value, false)
  .map((segs, k) => ({
    n: k + 1,
    segs: segs.map((seg) => ({ text: seg.text, tone: seg.kind === 'text' ? seg.tone : null })),
  })))
const fileName = computed(() => `flip.${EXT[lang.value]}`)
const launchText = computed(() => flipLaunchLine(LAB_LAUNCH, lang.value))

const lineInfo = computed(() => {
  const active = new Set<number>()
  const badges = new Map<number, { text: string; kind: 'wave' | 'sync' }[]>()
  const ep = curEpoch.value
  if (!ep) return { active, barrier: null as number | null, race: false, badges }

  const push = (ln: number, text: string, kind: 'wave' | 'sync') => {
    const list = badges.get(ln) ?? []
    list.push({ text, kind })
    badges.set(ln, list)
  }

  for (const c of ep.cells) {
    if (!c.present) continue
    for (const st of c.subSteps) active.add(st.line)
    const nonBar = c.subSteps.filter((s) => s.kind !== 'barrier')
    const keyStep = [...nonBar].reverse().find((s) => s.kind === 'stmt') ?? nonBar[nonBar.length - 1]
    if (keyStep) push(keyStep.line, `W${c.wave}:${c.workActive}`, 'wave')
  }
  const barrier = ep.barrier?.line ?? null
  if (barrier !== null) {
    active.add(barrier)
    push(barrier, `‖ ${ep.barrier!.total}/${ep.barrier!.total} 到齐`, 'sync')
  }
  return { active, barrier, race: Boolean(ep.raceNote), badges }
})

const finished = computed(() => Boolean(result.value) && (epoch.value < 0 || epoch.value >= epochs.value.length - 1 || Boolean(curEpoch.value?.raceNote)))
const readout = computed(() => (result.value && finished.value ? labText(wait.value, result.value) : ''))
const examples = computed(() => {
  if (!result.value || !finished.value) return null
  const races = shelfRaces(result.value)
  if (!races.total) return null
  const picks = [races.early[0], races.lucky[0]].filter((r) => r !== undefined)
  return { total: races.total, items: picks.map((r) => raceText(r, LAB_LAUNCH.grid)) }
})
</script>

<template>
  <section class="sl" :aria-labelledby="titleId">
    <header class="sl__head">
      <span class="sl__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="sl__title">{{ isMove ? '挪一挪同步：写在哪才管用' : '并排看：同时放上货架，等齐再交叉取' }}</strong>
      <span class="sl__tag">模拟</span>
    </header>
    <p class="sl__rules">
      <template v-if="isMove">还是这张工作单、这 {{ LAB_LAUNCH.block }} 个线程。用下面的选项把同步挪到放之前，或者删掉，观察同步闸门消失后两支小队怎样脱节出错。</template>
      <template v-else>派 1 组 {{ LAB_LAUNCH.block }} 个线程，排成两支并行小队：线程 0～{{ WAVE - 1 }} 是小队 0（管左半区），{{ WAVE }}～{{ 2 * WAVE - 1 }} 是小队 1（管右半区）。两队同时把数放上货架，在同步闸门等齐后再交叉取对面。</template>
    </p>

    <div v-if="isMove" class="sl__knobs">
      <Knob label="同步写在哪" :code="lang === 'hip' ? '__syncthreads()' : 'syncthreads()'" :options="WAIT_OPTIONS" v-model="wait" />
    </div>

    <div class="sl__code" data-hg-theme="dark" role="group" :aria-label="`${fileName} 的代码`">
      <p class="sl__file">
        <span>{{ fileName }}</span>
        <span class="sl__file-launch">{{ launchText }}</span>
      </p>
      <div class="sl__listing" translate="no">
        <div class="sl__lines">
          <div
            v-for="row in lines"
            :key="row.n"
            class="sl__line"
            :class="{
              'is-wait': lineInfo.barrier === row.n,
              'is-race': lineInfo.race && lineInfo.active.has(row.n) && lineInfo.barrier !== row.n,
              'is-current': lineInfo.active.has(row.n) && lineInfo.barrier !== row.n,
            }"
          >
            <span class="sl__ln" aria-hidden="true">{{ row.n }}</span>
            <span class="sl__lc"><span
              v-for="(seg, k) in row.segs"
              :key="k"
              :class="seg.tone ? `is-${seg.tone}` : undefined"
            >{{ seg.text }}</span></span>
            <span v-if="lineInfo.badges.get(row.n)?.length" class="sl__chips" aria-hidden="true">
              <span
                v-for="(b, idx) in lineInfo.badges.get(row.n)"
                :key="idx"
                class="sl__chip"
                :class="`is-${b.kind}`"
              >{{ b.text }}</span>
            </span>
          </div>
        </div>
      </div>
    </div>

    <p v-if="problem" class="sl__problem" role="alert">{{ problem }}</p>

    <ShelfBoard
      v-model:epoch="epoch"
      :result="result"
      :launch="LAB_LAUNCH"
      :source="source"
      empty-text="模拟器准备中……"
    />

    <p v-if="readout" class="sl__readout"><RichText :text="readout" /></p>
    <div v-if="examples" class="sl__races">
      <p class="sl__races-title">模拟器记下的数据竞争：{{ examples.total }} 处，比如</p>
      <ul>
        <li v-for="text in examples.items" :key="text">{{ text }}</li>
      </ul>
      <p class="sl__races-note">模拟器为了稳定复现问题，在没有同步时让小队 0 先走；真卡上两支小队同时往前跑，谁快谁慢不固定，只要缺少同步就随时会读到没放好的格子。</p>
    </div>
  </section>
</template>

<style scoped>
.sl {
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

.sl__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.sl__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.sl__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.sl__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.sl__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.sl__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.sl__code {
  min-width: 0;
  overflow: hidden;
  border: var(--hg-border-width) solid var(--hg-code-dot);
  border-radius: 12px;
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.sl__file {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin: 0;
  padding: 8px 14px;
  border-bottom: var(--hg-border-width) solid var(--hg-code-dot);
  color: var(--hg-code-file);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
}

.sl__file-launch {
  color: var(--hg-code-safe);
}

.sl__listing {
  overflow-x: auto;
  padding: 8px 0;
}

.sl__lines {
  min-width: max-content;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  line-height: 1.75;
}

.sl__line {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 0 14px 0 0;
  border-left: 2px solid transparent;
}

.sl__line.is-current {
  border-left-color: var(--hg-code-highlight);
  background: color-mix(in srgb, var(--hg-code-highlight) 12%, transparent);
}

.sl__line.is-wait {
  border-left-color: var(--hg-code-safe);
  background: color-mix(in srgb, var(--hg-code-safe) 14%, transparent);
}

.sl__line.is-race {
  border-left-color: var(--hg-error);
  background: color-mix(in srgb, var(--hg-error) 16%, transparent);
}

.sl__ln {
  width: 34px;
  padding-right: 4px;
  color: var(--hg-code-line-number);
  font-size: 11.5px;
  text-align: right;
  user-select: none;
}

.sl__lc {
  white-space: pre;
  flex: 1;
}

.sl__lc .is-keyword {
  color: var(--hg-code-keyword);
}

.sl__lc .is-comment {
  color: var(--hg-code-file);
}

.sl__chips {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  margin-left: auto;
}

.sl__chip {
  padding: 0 6px;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-group-0) 45%, transparent);
  border-radius: var(--hg-radius-pill);
  background: color-mix(in srgb, var(--hg-group-0) 18%, transparent);
  color: var(--hg-sky-ink);
  font-size: 10.5px;
  font-weight: 700;
  line-height: 1.5;
}

.sl__chip.is-sync {
  border-color: color-mix(in srgb, var(--hg-code-safe) 50%, transparent);
  background: color-mix(in srgb, var(--hg-code-safe) 18%, transparent);
  color: var(--hg-code-safe);
}

.sl__problem {
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-error);
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-size: 14px;
}

.sl__readout {
  margin: 0;
  color: var(--hg-ink);
  font-size: 15px;
  font-weight: 600;
}

.sl__races {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-error);
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
  font-size: 14px;
}

.sl__races-title {
  margin: 0;
  color: var(--hg-error-ink);
  font-weight: 700;
}

.sl__races ul {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding-left: 18px;
}

.sl__races-note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 640px) {
  .sl {
    padding: 16px;
  }
}
</style>
