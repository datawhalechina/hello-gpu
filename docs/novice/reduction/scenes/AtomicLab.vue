<script setup lang="ts">
/**
 * 1-10 探索三「大家往同一格加」（关卡自己的 scenes，不用登记组件）：add_all 工作单写死，派 2 组、每组 64 个线程，
 * 每个线程把自己的 a[i] 加进 out[0]（a[j] = j + 1，一共 128 个数）。
 *
 * 重点对比两种节奏：
 * - 普通加（out[0] += a[i]）：不排队！32 个线程「同时读旧值 -> 同时算 -> 同时写回撞车」，31 个数瞬间被盖掉；
 * - 原子加（atomicAdd）：硬件旋转闸口每次只放 1 个线程进去「读 -> 加 -> 写」，其余线程在门外排队干等，out[0] 一个数一个数往上跳！
 */
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from 'vue'
import Knob from '@kit/Knob.vue'
import { buildRequest } from '@kit/sandbox/run.ts'
import { codeLines } from '@kit/sandbox/template.ts'
import RichText from '@kit/RichText.vue'
import { createSimClient, type SimClient } from '@sim/client.ts'
import type { RunResult } from '@sim/lockstep.ts'
import type { Lang } from '@sim/syntax/ast.ts'
import { useProgress } from '@course/useProgress.ts'
import {
  ADD_ARGS, ADD_LAUNCH, ADD_LINE, ADD_MODES, ADD_TOTAL, DEFAULT_ADD_MODE, addAllCode, addText, launchLine, outWrites,
  type AddMode,
} from '../challenge.ts'

const progress = useProgress()
const titleId = `${useId()}-title`
const MODE_OPTIONS = [...ADD_MODES]
const EXT: Record<Lang, string> = { hip: 'hip', python: 'py' }

const mode = ref<AddMode>(DEFAULT_ADD_MODE)
const mounted = ref(false)
const lang = computed<Lang>(() => (mounted.value ? progress.state.prefs.lang : 'hip'))

const run = shallowRef<{ mode: AddMode; lang: Lang; result: RunResult } | null>(null)
const problem = ref('')

/** 当前聚焦哪一支小队（0..3）；-1 表示看全部 4 支小队静态汇总 */
const focusIdx = ref(0)
/** 原子加模式下：本小队 32 个线程当前已排队加到第几个（1..32） */
const tickPos = ref(32)
const tickPlaying = ref(false)
/** 是否正在连播全部 4 支小队（共 128 人一个一个加） */
const chainAllSquads = ref(false)
/** 普通加模式下：「同时读 -> 同时算 -> 同时写回撞车」三拍阶段 */
const plainPhase = ref<'read' | 'calc' | 'crash'>('crash')

let tickTimer: ReturnType<typeof setTimeout> | null = null
let plainTimer1: ReturnType<typeof setTimeout> | null = null
let plainTimer2: ReturnType<typeof setTimeout> | null = null
let client: SimClient | null = null

function isReducedMotion(): boolean {
  if (progress.state.prefs.reducedMotion || progress.state.prefs.plain) return true
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

function stopTimers() {
  if (tickTimer !== null) clearTimeout(tickTimer)
  tickTimer = null
  if (plainTimer1 !== null) clearTimeout(plainTimer1)
  plainTimer1 = null
  if (plainTimer2 !== null) clearTimeout(plainTimer2)
  plainTimer2 = null
  tickPlaying.value = false
  chainAllSquads.value = false
}

const result = computed(() => {
  const r = run.value
  return r && r.mode === mode.value && r.lang === lang.value && r.result.ok ? r.result : null
})

const source = computed(() => addAllCode(mode.value, lang.value))
const lines = computed(() => codeLines({ source: source.value, ranges: [] }, lang.value, false)
  .map((segs, k) => ({
    n: k + 1,
    segs: segs.map((seg) => ({ text: seg.text, tone: seg.kind === 'text' ? seg.tone : null })),
  })))
const addLine = computed(() => source.value.split('\n').findIndex((row) => row.includes(ADD_LINE[mode.value][lang.value])) + 1)
const fileName = computed(() => `add_all.${EXT[lang.value]}`)
const launchText = computed(() => launchLine('add_all', ADD_LAUNCH, lang.value))

const aData = 'a' in ADD_ARGS && 'data' in ADD_ARGS.a ? Array.from(ADD_ARGS.a.data) : []

const rows = computed(() => {
  const r = result.value
  if (!r) return []
  return outWrites(r, ADD_ARGS).map((w, idx) => {
    const who = `block ${w.block} 的小队 ${w.wave}`
    const firstGlobal = w.block * ADD_LAUNCH.block + w.wave * (r.wave || 32)
    let runningSum = w.before
    const laneDetails = Array.from({ length: w.lanes }, (_, l) => {
      const th = w.wave * (r.wave || 32) + l
      const gIdx = firstGlobal + l
      const aVal = aData[gIdx] ?? 0
      const itemBefore = w.op === 'atomic' ? runningSum : (w.seen ?? w.before)
      const itemAfter = itemBefore + aVal
      if (w.op === 'atomic') runningSum = itemAfter
      const survived = w.op === 'atomic' || w.kept === th
      return {
        lane: l,
        thread: th,
        gIdx,
        aVal,
        itemBefore,
        itemAfter,
        survived,
        queueOrder: idx * 32 + l + 1,
      }
    })
    const text = w.op === 'store'
      ? `${w.lanes} 个线程不排队同时读到旧值 \`out[0] = ${w.seen}\`，同时写回时 31 个结果被盖掉，只留下 \`t = ${w.kept}\` 的 $${w.seen} + ${aData[w.block * ADD_LAUNCH.block + (w.kept ?? 0)] ?? 0} = ${w.after}$。`
      : `${w.lanes} 个线程在原子闸口排成 #${idx * 32 + 1}～#${idx * 32 + w.lanes} 一个接一个加：\`out[0]\` 从 ${w.before} 逐次跳到 ${w.after}。`
    return {
      idx,
      key: `${w.block}:${w.wave}`,
      block: w.block,
      wave: w.wave,
      lanes: w.lanes,
      op: w.op,
      seen: w.seen,
      before: w.before,
      after: w.after,
      kept: w.kept,
      who,
      text,
      laneDetails,
    }
  })
})

const curRow = computed(() => (focusIdx.value >= 0 ? rows.value[focusIdx.value] ?? null : null))

function scheduleAtomicTick() {
  if (!tickPlaying.value) return
  const row = curRow.value
  if (!row || row.op !== 'atomic') {
    stopTimers()
    return
  }
  const delay = chainAllSquads.value ? 42 : 82
  tickTimer = setTimeout(() => {
    const r = curRow.value
    if (!tickPlaying.value || !r) {
      stopTimers()
      return
    }
    if (tickPos.value < r.lanes) {
      tickPos.value++
      scheduleAtomicTick()
    } else if (chainAllSquads.value && focusIdx.value + 1 < rows.value.length) {
      focusIdx.value++
      tickPos.value = 1
      scheduleAtomicTick()
    } else {
      stopTimers()
    }
  }, delay)
}

function playSquadAnim(allSquads = false) {
  stopTimers()
  if (!rows.value.length) return
  if (focusIdx.value < 0 || allSquads) focusIdx.value = 0
  const row = rows.value[focusIdx.value]
  if (!row) return

  if (isReducedMotion()) {
    tickPos.value = row.lanes
    plainPhase.value = 'crash'
    return
  }

  if (row.op === 'atomic') {
    tickPos.value = 1
    tickPlaying.value = true
    chainAllSquads.value = allSquads
    scheduleAtomicTick()
  } else {
    plainPhase.value = 'read'
    plainTimer1 = setTimeout(() => {
      plainPhase.value = 'calc'
      plainTimer2 = setTimeout(() => {
        plainPhase.value = 'crash'
        if (allSquads && focusIdx.value + 1 < rows.value.length) {
          tickTimer = setTimeout(() => {
            focusIdx.value++
            playSquadAnim(true)
          }, 520)
        }
      }, 460)
    }, 460)
  }
}

function toggleTickPlay() {
  const row = curRow.value
  if (!row) return
  if (tickPlaying.value) {
    stopTimers()
    return
  }
  if (row.op === 'atomic') {
    if (tickPos.value >= row.lanes) tickPos.value = 1
    tickPlaying.value = true
    chainAllSquads.value = false
    scheduleAtomicTick()
  } else {
    playSquadAnim(false)
  }
}

function stepOneThread() {
  stopTimers()
  if (focusIdx.value < 0) focusIdx.value = 0
  const row = curRow.value
  if (!row || row.op !== 'atomic') return
  if (tickPos.value >= row.lanes) tickPos.value = 1
  else tickPos.value++
}

function finishCurSquad() {
  stopTimers()
  const row = curRow.value
  if (!row) return
  tickPos.value = row.lanes
  plainPhase.value = 'crash'
}

function pickSquad(idx: number) {
  stopTimers()
  focusIdx.value = idx
  playSquadAnim(false)
}

function stepSquad(dir: -1 | 1) {
  stopTimers()
  if (!rows.value.length) return
  const next = focusIdx.value < 0
    ? (dir > 0 ? 0 : rows.value.length - 1)
    : Math.max(0, Math.min(rows.value.length - 1, focusIdx.value + dir))
  focusIdx.value = next
  playSquadAnim(false)
}

async function simulate(autoAnimate = false) {
  if (!client) return
  stopTimers()
  const l = lang.value
  const m = mode.value
  try {
    const res = await client.run(buildRequest(addAllCode(m, l), l, ADD_LAUNCH, ADD_ARGS))
    run.value = { mode: m, lang: l, result: res }
    focusIdx.value = 0
    problem.value = ''
    if (autoAnimate) {
      playSquadAnim(false)
    } else {
      tickPos.value = 32
      plainPhase.value = 'crash'
    }
  } catch (err) {
    if ((err as Error).name !== 'AbortError') problem.value = `实验没跑起来：${(err as Error).message}。刷新页面再试一次。`
  }
}

watch(mode, () => simulate(true))
watch(lang, () => simulate(false))

onMounted(() => {
  mounted.value = true
  client = createSimClient()
  simulate(false)
})

onBeforeUnmount(() => {
  stopTimers()
  client?.dispose()
})

const curTickItem = computed(() => {
  const r = curRow.value
  if (!r || r.op !== 'atomic') return null
  const c = Math.max(1, Math.min(r.lanes, tickPos.value))
  return r.laneDetails[c - 1] ?? null
})

const shownOut = computed(() => {
  const r = curRow.value
  if (!r) return result.value?.arrays.out?.[0] ?? 0
  if (r.op === 'atomic') return curTickItem.value?.itemAfter ?? r.after
  if (plainPhase.value !== 'crash') return r.seen ?? r.before
  return r.after
})

const readout = computed(() => (result.value ? addText(mode.value, result.value) : ''))
const wrong = computed(() => (result.value?.arrays.out?.[0] ?? ADD_TOTAL) !== ADD_TOTAL)
</script>

<template>
  <section class="al" :aria-labelledby="titleId">
    <header class="al__head">
      <span class="al__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="al__title">大家往同一格加：同时撞车 vs 一个一个排队</strong>
      <span class="al__tag">模拟</span>
    </header>
    <p class="al__rules">派 {{ ADD_LAUNCH.grid }} 组、每组 {{ ADD_LAUNCH.block }} 个线程，<code>a</code> 里一共 {{ ADD_LAUNCH.grid * ADD_LAUNCH.block }} 个数，<code>a[j] = j + 1</code>。切换下面的选项对比「不排队一窝蜂写回」与「原子闸口一个接一个加」。</p>

    <div class="al__knobs">
      <Knob label="往 `out[0]` 上加" :options="MODE_OPTIONS" v-model="mode" />
    </div>

    <div class="al__code" data-hg-theme="dark" role="group" :aria-label="`${fileName} 的代码`">
      <p class="al__file">
        <span>{{ fileName }}</span>
        <span class="al__file-launch">{{ launchText }}</span>
      </p>
      <div class="al__listing" translate="no">
        <div class="al__lines">
          <div v-for="row in lines" :key="row.n" class="al__line" :class="{ 'is-current': addLine === row.n }">
            <span class="al__ln" aria-hidden="true">{{ row.n }}</span>
            <span class="al__lc"><span
              v-for="(seg, k) in row.segs"
              :key="k"
              :class="seg.tone ? `is-${seg.tone}` : undefined"
            >{{ seg.text }}</span><span v-if="addLine === row.n" class="al__sr">（上面的选项换的是这一行）</span></span>
          </div>
        </div>
      </div>
    </div>

    <p v-if="problem" class="al__problem" role="alert">{{ problem }}</p>
    <p v-else-if="!result" class="al__wait">模拟器准备中……</p>
    <template v-else>
      <!-- 播放与单步控制栏 -->
      <div class="al__stepper" role="group" aria-label="逐小队与逐线程观察写 out[0]">
        <div class="al__step-btns">
          <button type="button" class="al__btn is-primary" :aria-pressed="tickPlaying && chainAllSquads" @click="tickPlaying && chainAllSquads ? stopTimers() : playSquadAnim(true)">
            {{ tickPlaying && chainAllSquads ? '暂停' : (mode === 'atomic' ? '连播 128 人一个一个加' : '连播 4 小队同时撞车') }}
          </button>
          <button type="button" class="al__btn" @click="playSquadAnim(false)">
            {{ mode === 'atomic' ? '↻ 重播本队排队' : '↻ 重播本队撞车' }}
          </button>
          <button v-if="mode === 'atomic'" type="button" class="al__btn" @click="stepOneThread">+1 人单步加</button>
          <button type="button" class="al__btn" :disabled="focusIdx <= 0" @click="stepSquad(-1)">← 上一小队</button>
          <button type="button" class="al__btn" :disabled="focusIdx >= rows.length - 1 && focusIdx >= 0" @click="stepSquad(1)">下一小队 →</button>
          <button type="button" class="al__btn" :aria-pressed="focusIdx < 0" @click="stopTimers(); focusIdx = -1">看 4 队总览</button>
        </div>
        <span class="al__step-pos">
          <template v-if="curRow && curRow.op === 'atomic' && curTickItem">
            排队第 {{ curTickItem.queueOrder }} / 128 人（本队 {{ tickPos }}/{{ curRow.lanes }}）
          </template>
          <template v-else-if="curRow">正在看第 {{ focusIdx + 1 }} / {{ rows.length }} 小队</template>
          <template v-else>全部 4 支小队汇总</template>
        </span>
      </div>

      <div class="al__funnel" :class="wrong ? 'is-race' : 'is-atomic'">
        <div class="al__squads" role="group" aria-label="点选小队细看">
          <button
            v-for="row in rows"
            :key="row.key"
            type="button"
            class="al__sq"
            :class="{ 'is-focused': focusIdx === row.idx, 'is-dim': focusIdx >= 0 && focusIdx > row.idx }"
            :style="{ '--blk': `var(--hg-group-${row.block % 6})`, '--blk-soft': `var(--hg-group-${row.block % 6}-soft)` }"
            @click="pickSquad(row.idx)"
          >
            <span class="al__sq-name"><span class="al__sq-dot" />b{{ row.block }}·小队{{ row.wave }}</span>
            <span class="al__sq-meta">{{ row.before }} → {{ row.after }}</span>
          </button>
        </div>

        <div class="al__gate">
          <template v-if="wrong">
            <span class="al__gate-bad">
              {{ plainPhase === 'read' ? '① 32 人同时读出同一个旧值！' : plainPhase === 'calc' ? '② 32 人同时各自相加！' : '! ③ 32 人同时写回撞车：31 个数被盖掉！' }}
            </span>
          </template>
          <template v-else>
            <span class="al__gate-ok">
              <template v-if="curTickItem">
                ‖ 独占闸口 #{{ curTickItem.queueOrder }}：t{{ curTickItem.thread }} 算 {{ curTickItem.itemBefore }} + {{ curTickItem.aVal }} ⇒ {{ curTickItem.itemAfter }}
              </template>
              <template v-else>‖ 硬件原子闸口：128 个线程排成一列逐个累加</template>
            </span>
          </template>
        </div>

        <div class="al__target" :class="wrong ? 'is-wrong' : 'is-right'">
          <span class="al__target-lbl">显存 <code>out[0]</code></span>
          <strong :key="`al-out-${shownOut}`" class="al__target-val">{{ shownOut }}</strong>
          <span class="al__target-sub">
            <template v-if="curRow && curRow.op === 'atomic' && curTickItem">
              刚加 +{{ curTickItem.aVal }}（门外还剩 {{ curRow.lanes - tickPos }} 人等）
            </template>
            <template v-else-if="curRow">本队写后（写前 {{ curRow.before }}）</template>
            <template v-else>{{ wrong ? `应为 ${ADD_TOTAL}（丢了 ${ADD_TOTAL - shownOut}）` : `正确 = ${ADD_TOTAL}（排 128 次队）` }}</template>
          </span>
        </div>
      </div>

      <!-- 当前聚焦小队的 32 个线程实时动画网格 -->
      <section
        v-if="curRow"
        class="al__micro"
        :style="{ '--blk': `var(--hg-group-${curRow.block % 6})`, '--blk-soft': `var(--hg-group-${curRow.block % 6}-soft)` }"
        :aria-label="`${curRow.who} 的 32 个线程写回明细`"
      >
        <div class="al__micro-head">
          <strong>{{ curRow.who }} 的 32 个线程执行第 {{ addLine }} 行</strong>
          <div v-if="curRow.op === 'atomic'" class="al__micro-ctrls">
            <span class="al__micro-tag is-ok">一个接一个过闸：已加 {{ tickPos }}/{{ curRow.lanes }} 人 · 等候 {{ curRow.lanes - tickPos }} 人</span>
            <button v-if="tickPos < curRow.lanes" type="button" class="al__mini-btn" @click="toggleTickPlay">{{ tickPlaying ? '暂停' : '继续' }}</button>
            <button v-if="tickPos < curRow.lanes" type="button" class="al__mini-btn" @click="finishCurSquad">快进排完本队</button>
          </div>
          <span v-else class="al__micro-tag is-bad">
            {{ plainPhase === 'read' ? '不排队：32 人同一拍读旧值' : plainPhase === 'calc' ? '32 人同时算旧值 + a[i]' : '31 个数被覆盖 ✗ · 仅留 1 个 ✓' }}
          </span>
        </div>

        <div class="al__lanes" aria-hidden="true">
          <div
            v-for="item in curRow.laneDetails"
            :key="item.lane"
            class="al__lane-cell"
            :class="curRow.op === 'atomic'
              ? (item.lane + 1 < tickPos ? 'is-atomic-done' : item.lane + 1 === tickPos ? 'is-atomic-now' : 'is-atomic-wait')
              : (plainPhase !== 'crash' ? 'is-plain-rush' : item.survived ? 'is-kept' : 'is-lost')"
            :title="curRow.op === 'store'
              ? `t=${item.thread}: 读旧值 ${curRow.seen} + a[${item.gIdx}](${item.aVal}) = ${item.itemAfter}${item.survived ? '（最后留下）' : '（被覆盖丢弃！）'}`
              : `排队 #${item.queueOrder} · t=${item.thread}: ${item.itemBefore} + ${item.aVal} = ${item.itemAfter}`"
          >
            <small class="al__lane-id">{{ curRow.op === 'atomic' ? `#${item.queueOrder}` : `t${item.thread}` }}</small>
            <small class="al__lane-state">
              <template v-if="curRow.op === 'atomic'">
                {{ item.lane + 1 < tickPos ? '✓' : item.lane + 1 === tickPos ? '▶加' : '等…' }}
              </template>
              <template v-else>
                {{ plainPhase === 'read' ? `读${curRow.seen}` : plainPhase === 'calc' ? `=${item.itemAfter}` : (item.survived ? '留下' : '✗') }}
              </template>
            </small>
            <span>+{{ item.aVal }}</span>
          </div>
        </div>

        <p class="al__micro-desc"><RichText :text="curRow.text" /></p>
      </section>

      <!-- 4 队的一句话列表只在「看 4 队总览」时出现；选中某一队时，那一队的说明已经写在上面格子下面，不再重复 -->
      <ol v-if="!curRow" class="al__rows" aria-label="每支小队往 out[0] 写的那一下">
        <li
          v-for="row in rows"
          :key="row.key"
          class="al__row"
          @click="pickSquad(row.idx)"
        >
          <span class="al__who">{{ row.who }}</span>
          <span><RichText :text="row.text" /></span>
        </li>
      </ol>
      <p class="al__readout" :class="{ 'is-wrong': wrong }" aria-live="polite"><RichText :text="readout" /></p>
      <p v-if="wrong" class="al__note">模拟器让小队一支接一支走，同一步写同一格时留下最后一个线程的。真卡上留下哪一个、几支小队谁先谁后，都说不准，可总有数被盖掉。</p>
    </template>
  </section>
</template>

<style scoped>
.al {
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
  font-variant-numeric: tabular-nums;
}

.al__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.al__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.al__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.al__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.al__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.al__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.al__code {
  min-width: 0;
  overflow: hidden;
  border: var(--hg-border-width) solid var(--hg-code-dot);
  border-radius: 12px;
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
}

.al__file {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin: 0;
  padding: 6px 12px;
  border-bottom: var(--hg-border-width) solid var(--hg-code-dot);
  color: var(--hg-code-file);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  line-height: 1.6;
}

.al__file-launch {
  color: var(--hg-code-safe);
}

.al__listing {
  position: relative;
  overflow-x: auto;
}

.al__lines {
  width: max-content;
  min-width: 100%;
  padding: 8px 0;
  font-family: var(--hg-font-mono);
  font-size: 13px;
  line-height: 1.75;
}

.al__line {
  display: grid;
  grid-template-columns: 3.2em minmax(0, 1fr);
  white-space: pre;
}

.al__ln {
  position: sticky;
  left: 0;
  z-index: 1;
  padding: 0 10px 0 14px;
  background: var(--hg-code-bg);
  color: var(--hg-code-line-number);
  text-align: right;
  user-select: none;
}

.al__lc {
  padding: 0 14px 0 6px;
}

.is-keyword {
  color: var(--hg-code-keyword);
}

.is-comment {
  color: var(--hg-code-file);
}

.al__line.is-current > span {
  background-image: linear-gradient(color-mix(in srgb, var(--hg-code-highlight) 16%, transparent), color-mix(in srgb, var(--hg-code-highlight) 16%, transparent));
}

.al__line.is-current .al__ln {
  color: var(--hg-code-highlight);
}

.al__line.is-current .al__ln::before {
  content: '▶';
  position: absolute;
  left: 3px;
  width: 10px;
  color: var(--hg-code-highlight);
  font-size: 9px;
  font-weight: 700;
  text-align: center;
}

.al__problem {
  margin: 0;
  color: var(--hg-error-ink);
  font-size: 15px;
}

.al__wait {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
}

.al__stepper {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 8px 12px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.al__step-btns {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}

.al__btn {
  min-height: 32px;
  padding: 0 11px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface);
  color: var(--hg-ink);
  font: inherit;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}

.al__btn.is-primary {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
}

.al__btn[aria-pressed='true']:not(.is-primary) {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.al__btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.al__step-pos {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 600;
}

.al__funnel {
  display: grid;
  grid-template-columns: minmax(0, 1.3fr) minmax(0, 1.15fr) auto;
  gap: 10px;
  align-items: center;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: 12px;
  background: var(--hg-surface-2);
}

.al__squads {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}

.al__sq {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 8px;
  border: var(--hg-border-width) solid var(--blk);
  border-radius: var(--hg-radius-tag);
  background: var(--blk-soft);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  cursor: pointer;
}

.al__sq.is-focused {
  outline: 2px solid var(--hg-ink);
  outline-offset: -1px;
}

.al__sq.is-dim {
  opacity: 0.65;
}

.al__sq-name {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-weight: 700;
}

.al__sq-dot {
  width: 7px;
  height: 7px;
  border-radius: var(--hg-radius-pill);
  background: var(--blk);
}

.al__sq-meta {
  color: var(--hg-ink-2);
  font-size: 10.5px;
}

.al__gate {
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
}

.al__gate-bad,
.al__gate-ok {
  padding: 6px 10px;
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 700;
  line-height: 1.4;
}

.al__gate-bad {
  border: var(--hg-border-width) dashed var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.al__gate-ok {
  border: var(--hg-border-width) solid var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.al__target {
  display: flex;
  flex-direction: column;
  align-items: center;
  min-width: 140px;
  padding: 8px 14px;
  border: 1.5px solid var(--hg-border-strong);
  border-radius: 10px;
  background: var(--hg-surface);
  text-align: center;
}

.al__target.is-wrong {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.al__target.is-right {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.al__target-lbl {
  font-family: var(--hg-font-mono);
  font-size: 11px;
}

.al__target-val {
  font-family: var(--hg-font-mono);
  font-size: 21px;
  line-height: 1.2;
}

.al__target-sub {
  font-size: 11px;
}

/* ── 32 线程微观明细 ── */
.al__micro {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--blk);
  border-radius: 12px;
  background: var(--hg-surface);
}

.al__micro-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 13px;
}

.al__micro-ctrls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px;
}

.al__mini-btn {
  padding: 2px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 700;
  cursor: pointer;
}

.al__micro-tag {
  padding: 2px 8px;
  border-radius: var(--hg-radius-pill);
  font-family: var(--hg-font-mono);
  font-size: 11px;
  font-weight: 700;
}

.al__micro-tag.is-bad {
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
}

.al__micro-tag.is-ok {
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.al__lanes {
  display: grid;
  grid-template-columns: repeat(8, minmax(0, 1fr));
  gap: 4px;
}

.al__lane-cell {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  height: 35px;
  padding-top: 8px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  font-size: 10.5px;
  font-weight: 700;
  transition: transform 90ms ease-out, background-color 90ms ease-out;
}

.al__lane-id {
  position: absolute;
  top: 1px;
  left: 3px;
  font-size: 7.5px;
  font-weight: 500;
  line-height: 1;
  opacity: 0.72;
}

.al__lane-state {
  position: absolute;
  top: 1px;
  right: 3px;
  font-size: 7.5px;
  font-weight: 700;
  line-height: 1;
}

.al__lane-cell.is-atomic-done {
  border-color: var(--hg-accent);
  background: var(--hg-accent-soft);
  color: var(--hg-accent-ink);
}

.al__lane-cell.is-atomic-now {
  border-color: var(--hg-ink);
  background: var(--hg-ink);
  color: var(--hg-surface);
  transform: scale(1.06);
  z-index: 2;
}

.al__lane-cell.is-atomic-wait {
  border-style: dashed;
  border-color: var(--hg-amber);
  background: color-mix(in srgb, var(--hg-amber) 12%, var(--hg-surface));
  color: var(--hg-amber-ink);
}

.al__lane-cell.is-plain-rush {
  border-color: var(--blk);
  background: var(--blk-soft);
  color: var(--hg-ink);
}

.al__lane-cell.is-lost {
  border-style: dashed;
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  text-decoration: line-through;
  opacity: 0.72;
}

.al__lane-cell.is-kept {
  border-color: var(--hg-ink);
  background: var(--blk-soft);
  color: var(--hg-ink);
  outline: 2px solid var(--hg-ink);
  outline-offset: -1px;
}

.al__micro-desc {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.al__rows {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 10px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  font-size: 13.5px;
  list-style: none;
}

.al__row {
  display: flex;
  flex-wrap: wrap;
  gap: 2px 10px;
  margin: 0;
  padding: 4px 6px;
  border-radius: var(--hg-radius-tag);
  cursor: pointer;
}

.al__who {
  flex: none;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  font-weight: 700;
}

.al__readout {
  margin: 0;
  color: var(--hg-ink);
  font-size: 15px;
  font-weight: 600;
}

.al__readout.is-wrong {
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-error);
  border-radius: var(--hg-radius-control);
  background: var(--hg-error-soft);
}

.al__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.al__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

@media (max-width: 760px) {
  .al__funnel {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 639px) {
  .al {
    padding: 16px 14px;
  }

  .al__knobs {
    padding: 12px 10px;
  }

  .al__lines {
    font-size: 12px;
  }

  .al__ln {
    padding: 0 8px 0 12px;
  }
}
</style>
