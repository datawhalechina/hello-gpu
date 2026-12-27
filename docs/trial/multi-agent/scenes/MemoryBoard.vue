<script setup lang="ts">
/**
 * 3-11 探索三「黑板与台账」（关卡自己的 scenes，不用登记组件）：核心交互里的洞察黑板与假设台账，对应 Notebook 动手第三段
 * 的 team.table()、team.notes()、team.cards() 和带着卡片做 rms_norm 的团队。
 *
 * 上半是 bias_gelu 团队回放完的台账（每个验证过的方向一行：预期、参考记录里那一步验证量的数、编排器写的结论、技术负责人
 * 写的教训）和黑板（每条连着它在台账里的证据）。下半是黑板存成经验卡片，交给 rms_norm 的团队。
 * 旋钮「收没收下照哪个」：录制时的结论（示意轨迹），或者参考机器上量的（reference.data.ts：这一关的参考记录，RX 9070 XT 上回放
 * 同一份轨迹时每一步验证的结论）。bias_gelu 四个方向两样都一样；rms_norm 的 one-pass 在 HIP 路线上刚超出噪声带、收下，
 * 同录制时，在 Triton 路线上落在噪声带里、没收下，照 Notebook 的规矩：照录的教训不写，指向它的黑板条目不留。HIP 路线另写
 * 铸造城 Boss 参考记录里同一对版本的那一次（没收下）。两条路线各放一份，显示哪一份由 <html data-hg-route> 上的 CSS 决定。
 */
import { computed, ref, useId } from 'vue'
import RichText from '@kit/RichText.vue'
import Knob from '@kit/Knob.vue'
import RouteSwitch from '../../../forge/agent-tools/scenes/RouteSwitch.vue'
import { data } from '../reference.data.ts'
import {
  TEAMS, VERDICTS, cardsNote, cardsOf, expectedText, referenceAccepted, referenceNote, replay,
  type LedgerRow, type Replay, type TraceRoute,
} from '../team.ts'

const uid = useId()
const titleId = `${uid}-title`
const ROUTES: readonly TraceRoute[] = ['hip', 'triton']
const ROUTE_NAMES: Record<TraceRoute, string> = { hip: 'HIP', triton: 'Triton' }

const basis = ref<'recorded' | 'reference'>('recorded')
const BASIS_OPTIONS = [
  { value: 'recorded', label: '录制时的结论（示意轨迹）' },
  { value: 'reference', label: '参考机器上量的（RX 9070 XT）' },
]

function evidenceText(row: LedgerRow): string {
  return `第 ${row.round} 轮 ${row.key}「${row.title}」${VERDICTS[row.verdict]}`
}

const views = computed(() => Object.fromEntries(ROUTES.map((route) => {
  const measured = data.routes[route]
  const options = (task: 'bias_gelu' | 'rms_norm') => (basis.value === 'reference' ? { accepted: referenceAccepted(TEAMS[task][route], measured) } : {})
  const bias = replay(TEAMS.bias_gelu[route], options('bias_gelu'))
  const cards = cardsOf(bias)
  const rms = replay(TEAMS.rms_norm[route], options('rms_norm'))
  const rmsRec = TEAMS.rms_norm[route]
  const plans = rmsRec.calls.flatMap((c) => (c.role === 'plan' ? [c] : []))
  const row = rms.ledger[0]
  const pair = measured.pairs[row.key]
  return [route, {
    bias, cards, rms, row,
    note: (key: string) => referenceNote(key, measured),
    cardsNote: cardsNote(rmsRec, cards),
    firstPlan: plans[0].output,
    stopPlan: plans[plans.length - 1].output,
    evidence: (r: Replay, keys: string[]) => keys.map((key) => r.ledger.findLast((x) => x.key === key)).filter((x): x is LedgerRow => Boolean(x)).map(evidenceText),
    readout: basis.value !== 'reference'
      ? `录制时：rms_norm 的团队第 1 轮就换上了 ${row.key}，黑板 ${rms.board.length} 条，又能存成卡片带到下一个任务。换成参考机器上量的看看。`
      : !row.mismatched
        ? `参考机器上：${row.key} 和起点配对比，配对改进的中位数 ${pair?.gain}，噪声带 ${pair?.noise}，刚超出，验证收下，和录制时一样。技术负责人${expectedText(row.expected)}，实测只有 ${pair?.gain}：起点的 $\\text{拷贝} / \\text{当前版本}$ 已经是 ${measured.rmsRoof}，本来就贴近屋顶。铸造城 Boss 的参考记录里同一对版本是 ${measured.bossOnePass.gain}（噪声带 ${measured.bossOnePass.noise}），没收下：改进和噪声带一样大的方向，换一次运行，结论就可能翻过来。`
        : `参考机器上：${row.key} 和起点配对比，配对改进的中位数 ${pair?.gain}，落在噪声带（${pair?.noise}）里，验证不收。技术负责人带着 ${cards.length} 张卡片、${expectedText(row.expected)}，都不算数：卡片只能帮它想到方向，不能推翻测量。这一行和录制时不一样：照录的教训不写，指向它的黑板条目不留，rms_norm 的团队一张卡片也交不出。起点的 $\\text{拷贝} / \\text{当前版本}$ 已经是 ${measured.rmsRoof}，本来就贴近屋顶。`,
  }]
})) as Record<TraceRoute, {
  bias: Replay
  cards: ReturnType<typeof cardsOf>
  rms: Replay
  row: LedgerRow
  note: (key: string) => ReturnType<typeof referenceNote>
  cardsNote: string | null
  firstPlan: { stop: boolean; reasoning: string; directions?: { key: string; title: string; expected: number | null }[] }
  stopPlan: { stop: boolean; reasoning: string }
  evidence: (r: Replay, keys: string[]) => string[]
  readout: string
}>)
</script>

<template>
  <section class="mb" :aria-labelledby="titleId">
    <header class="mb__head">
      <span class="mb__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="mb__title">台账、黑板和经验卡片</strong>
      <span class="mb__tag">示意轨迹 · 参考记录</span>
    </header>
    <p class="mb__rules">
      bias_gelu 的团队跑完以后，台账里每个验证过的方向一行，黑板上每条结论连着它在台账里的证据；黑板存成经验卡片，交给下一个任务 rms_norm 的团队。收没收下可以照录制时的结论，也可以照这一关参考记录里每一步验证量出来的（RX 9070 XT 上回放同一份轨迹）。
    </p>

    <RouteSwitch />
    <div class="mb__controls">
      <Knob label="收没收下照哪个" :options="BASIS_OPTIONS" v-model="basis" />
    </div>

    <div v-for="route in ROUTES" :key="route" class="mb__route" :data-route="route">
      <p class="mb__sub">bias_gelu · 假设台账（{{ views[route].bias.ledger.length }} 行，结论是编排器按验证写的）</p>
      <ol class="mb__rows" :aria-label="`假设台账（${ROUTE_NAMES[route]} 路线）`">
        <li v-for="r in views[route].bias.ledger" :key="r.key" class="mb__row" :class="`is-${r.verdict}`">
          <p class="mb__row-head">
            <span class="mb__round">第 {{ r.round }} 轮</span>
            <code translate="no">{{ r.key }}</code>「{{ r.title }}」
            <span class="mb__verdict">{{ VERDICTS[r.verdict] }}</span>
          </p>
          <p class="mb__line">{{ expectedText(r.expected) }}；<RichText :text="views[route].note(r.key)?.text ?? '参考机器上没量过。'" /></p>
          <p class="mb__line">教训：{{ r.lesson || '—' }}</p>
        </li>
      </ol>

      <p class="mb__sub">洞察黑板（{{ views[route].bias.board.length }} 条，技术负责人写；指不到台账的编排器不留）</p>
      <ol class="mb__board">
        <li v-for="item in views[route].bias.board" :key="item.text">
          {{ item.text }}
          <span class="mb__evidence">证据：{{ views[route].evidence(views[route].bias, item.keys).join('；') }}</span>
        </li>
      </ol>

      <div class="mb__next">
        <p class="mb__sub">带到下一个任务：rms_norm（{{ views[route].cards.length }} 张经验卡片，只交给技术负责人参考）</p>
        <p v-if="views[route].cardsNote" class="mb__line is-warn">{{ views[route].cardsNote }}</p>
        <blockquote class="mb__quote">第 1 轮 · 技术负责人的思路（照录）：{{ views[route].firstPlan.reasoning }}</blockquote>
        <p v-for="d in views[route].firstPlan.directions ?? []" :key="d.key" class="mb__line">
          派 <code translate="no">{{ d.key }}</code>「{{ d.title }}」：{{ expectedText(d.expected) }}
        </p>
        <div class="mb__row" :class="`is-${views[route].row.verdict}`" aria-live="polite">
          <p class="mb__row-head">
            <span class="mb__round">台账</span>
            <code translate="no">{{ views[route].row.key }}</code>「{{ views[route].row.title }}」
            <span class="mb__verdict">{{ VERDICTS[views[route].row.verdict] }}</span>
          </p>
          <p class="mb__line"><RichText :text="basis === 'reference' ? views[route].note(views[route].row.key)?.text ?? '' : '录制时：收下，换上了当前版本。'" /></p>
          <p class="mb__line">教训：{{ views[route].row.lesson || '—' }}<template v-if="views[route].row.mismatched">（和录制时不一样：照录的教训不写）</template></p>
        </div>
        <p class="mb__line">黑板：{{ views[route].rms.board.length }} 条</p>
        <ol v-if="views[route].rms.board.length" class="mb__board">
          <li v-for="item in views[route].rms.board" :key="item.text">{{ item.text }}</li>
        </ol>
        <p v-for="item in views[route].rms.dropped" :key="item.text" class="mb__line is-dropped">
          编排器没留：{{ item.text }}（{{ item.dropped === 'mismatch' ? '它的证据和录制时不一样' : '没有指向台账里的行' }}）
        </p>
        <blockquote class="mb__quote">第 2 轮 · 技术负责人说停（照录）：{{ views[route].stopPlan.reasoning }}</blockquote>
        <p v-if="views[route].row.mismatched" class="mb__line is-warn">这段思路是照录制时的结果写的：录制时 {{ views[route].row.key }} 换上了；这一次当前版本还是起点。</p>
      </div>

      <p class="mb__readout" :class="{ 'is-warn': views[route].row.mismatched }"><RichText :text="views[route].readout" /></p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签同 3-10 的几个场景。 */
.mb {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 20px 0;
  padding: 20px 22px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-card);
  background: var(--hg-surface);
  box-shadow: var(--hg-shadow);
  color: var(--hg-ink);
}

.mb__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.mb__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.mb__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.mb__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.mb__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.mb__controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
}

/* 默认（服务端渲染、没有偏好、偏好是 HIP）显示 HIP 那一份；属性是 triton 时反过来（同 RouteBlock）。 */
.mb__route {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.mb__route[data-route='triton'],
html[data-hg-route='triton'] .mb__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .mb__route[data-route='triton'] {
  display: flex;
}

.mb__sub {
  margin: 6px 0 0;
  font-size: 14px;
  font-weight: 600;
  overflow-wrap: anywhere;
}

.mb__rows,
.mb__board {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.mb__row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-left: 3px solid var(--hg-idle);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.mb__row.is-confirmed {
  border-left-color: var(--hg-accent-ink);
}

.mb__row.is-wrong {
  border-left-color: var(--hg-error);
}

.mb__row-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

.mb__round {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.mb__verdict {
  margin-left: auto;
  padding: 0 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  font-size: 12px;
  font-weight: 600;
}

.mb__line {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13.5px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.mb__line.is-warn,
.mb__line.is-dropped {
  color: var(--hg-error-ink);
}

.mb__board li {
  padding: 6px 12px;
  border-left: 3px solid var(--hg-violet);
  font-size: 14px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.mb__evidence {
  display: block;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.mb__next {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 12px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
}

.mb__quote {
  margin: 0;
  padding: 4px 12px;
  border-left: 3px solid var(--hg-violet);
  color: var(--hg-ink);
  font-size: 13.5px;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.mb__readout {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.6;
  overflow-wrap: anywhere;
}

.mb__readout.is-warn {
  padding: 8px 12px;
  border-left: 3px solid var(--hg-error);
  background: var(--hg-error-soft);
  font-weight: 500;
}

@media (max-width: 640px) {
  .mb {
    padding: 16px;
  }
}
</style>
