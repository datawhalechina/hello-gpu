<script setup lang="ts">
/**
 * 2-12 探索一「逐个调用工具」（关卡自己的 scenes，不用登记组件），对应 Notebook 动手第一段。
 *
 * 两个旋钮：调用哪个工具；交哪一份参数（起点、Agent 最后交上来的那一版、那一版再多传一个 shapes）。下面按顺序列出工具箱
 * 跑的每一步：过了、停在这里、没走到；再写出交给 Agent 的观察，一个键一行（同 Notebook 里显示的 Observation）。
 * 每张卡都不一样的数（耗时、带宽、编译用了几秒）不写数，只列出键名。源码按读者的路线显示（<html data-hg-route>）。
 * 数据在 toolbox.ts（callTool）：观察照参考记录（RX 9070 XT）里工具箱在真卡上跑出来的抄。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { CHECK_SHAPES, DONE, START, TIMING_SHAPE, TOOL_NAMES, callTool, type ArgKey, type StepName, type ToolName } from '../toolbox.ts'

const titleId = `${useId()}-title`

const tool = ref<ToolName>('check')
const arg = ref<ArgKey>('start')

const TOOL_OPTIONS = TOOL_NAMES.map((value) => ({ value, label: value }))
const ARG_OPTIONS: { value: ArgKey; label: string }[] = [
  { value: 'start', label: '起点' },
  { value: 'done', label: '最后一版' },
  { value: 'extra', label: '最后一版 + shapes' },
]

const STEPS: Record<StepName, { label: string; does: string }> = {
  compile: { label: '编译', does: 'HIP 编成一个 PyTorch 扩展；Triton 在第一种形状上启动一次，触发编译' },
  check: { label: '校验', does: `${CHECK_SHAPES.length} 种形状和 \`F.gelu(x + bias)\` 比，输出前后有护栏；遇到第一个出错的形状就停` },
  bench: { label: '计时', does: `${TIMING_SHAPE} 上预热、计时多次取中位数；计时以后再算一遍、再对一遍` },
  measure: { label: '测量', does: '同一个进程里量这一版、torch 的分步写法、拷贝一遍 `x`' },
  analyze: { label: '分析', does: '三个耗时变成 vs_torch、vs_copy、near_roof 和一句 next' },
}

const run = computed(() => callTool(tool.value, arg.value))

const steps = computed(() => run.value.steps.map((s, i) => ({
  ...s,
  num: i + 1,
  ...STEPS[s.name],
  state: s.status === 'pass' ? '✓ 过了' : s.status === 'fail' ? '✗ 停在这里' : run.value.stoppedAt === 'call' ? '没跑' : '没走到',
})))

/** 写成 Notebook 里的调用：多传参数时只能走 tools.call，Agent 调用工具也是这个样子。 */
const callText = computed(() => {
  if (arg.value === 'extra') return `tools.call("${tool.value}", {"source": run.final, "shapes": [[8]]})`
  return `tools.${tool.value}(${arg.value === 'start' ? 'tools.start' : 'run.final'})`
})

/** 一个键一行，同 Notebook 里 Observation 的样子（hello_gpu.agentlab 的 _json_text）。 */
const json = computed(() => {
  const rows = Object.entries(run.value.observation).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`)
  return `{\n${rows.join(',\n')}\n}`
})

const readout = computed(() => {
  const r = run.value
  if (r.stoppedAt === 'call') return '参数里多了 shapes：工具一步也没跑，交回 bad_arguments。形状、次数、误差都定在任务里，Agent 改不了。'
  if (r.stoppedAt === 'check') {
    if (tool.value === 'check') return '停在校验：第一种形状 1×4096 的第 0 个元素就不对。算出的是 `x + bias`，参考答案是 `GELU(x + bias)`。'
    return `${tool.value} 先跑校验，没过就停：交回的是校验的失败，tool 写着 ${tool.value}，stage 写着 check，没有耗时。`
  }
  if (tool.value === 'compile') return arg.value === 'start' ? '编译通过：起点没有语法错。compile 只编译，不校验。' : '编译通过。'
  if (tool.value === 'check') return `${CHECK_SHAPES.length} 种形状都对。`
  if (tool.value === 'bench') return `过了校验才计时：观察里有 ${TIMING_SHAPE} 上的耗时中位数、p10、p90 和有效带宽。`
  return '过了校验才测量、分析：观察里是 vs_torch、vs_copy、near_roof 和一句 next。'
})

const measuredText = computed(() => run.value.measured.join('、'))
</script>

<template>
  <section class="tc" :aria-labelledby="titleId">
    <header class="tc__head">
      <span class="tc__eyebrow" aria-hidden="true">TOOLS</span>
      <strong :id="titleId" class="tc__title">逐个调用工具</strong>
      <span class="tc__tag">观察在真卡（RX 9070 XT）上跑出来</span>
    </header>
    <p class="tc__rules">
      工具箱只有四个工具，每个只收一个参数 source：完整的源码。选一个工具、一份参数，看工具箱跑了哪几步，交回给 Agent 的观察是什么。
    </p>

    <div class="tc__knobs">
      <Knob label="工具" :options="TOOL_OPTIONS" v-model="tool" />
      <Knob label="交什么" :options="ARG_OPTIONS" v-model="arg" />
    </div>

    <p class="tc__call"><code translate="no">{{ callText }}</code></p>
    <details v-if="arg !== 'extra'" class="tc__fold">
      <summary>{{ arg === 'start' ? '起点：还没有 GELU，只加了偏置' : '最后一版：融合好的 bias + GELU' }}（按你的路线显示源码）</summary>
      <pre class="tc__route" data-route="hip" translate="no"><code>{{ (arg === 'start' ? START : DONE).hip }}</code></pre>
      <pre class="tc__route" data-route="triton" translate="no"><code>{{ (arg === 'start' ? START : DONE).triton }}</code></pre>
    </details>

    <ol class="tc__steps" :aria-label="`${tool} 依次跑的步骤`">
      <li v-for="s in steps" :key="s.name" class="tc__step" :class="`is-${s.status}`">
        <span class="tc__num" aria-hidden="true">{{ s.num }}</span>
        <span class="tc__name"><strong>{{ s.label }}</strong><span class="tc__does"><RichText :text="s.does" /></span></span>
        <span class="tc__state">{{ s.state }}</span>
      </li>
    </ol>

    <p class="tc__readout" aria-live="polite"><RichText :text="readout" /></p>

    <div class="tc__obs">
      <p class="tc__obs-head">交给 Agent 的观察</p>
      <pre translate="no"><code>{{ json }}</code></pre>
      <p v-if="measuredText" class="tc__note">
        过了的时候还有 <code translate="no">{{ measuredText }}</code>：在你的卡上量出来，每张卡不一样，这里不写数。<template v-if="tool === 'compile'">HIP 路线还有 cached：这份源码以前编译过没有。</template>
      </p>
      <p class="tc__note">每次调用，工具箱还记下 seconds：这次调用用了几秒，这里没列。</p>
    </div>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-7 到 2-11 的场景；一步一行同 2-11 的 FakeWalk。 */
.tc {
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

.tc p {
  margin: 0;
}

.tc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.tc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.tc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.tc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.tc__rules {
  color: var(--hg-ink-2);
  font-size: 15px;
}

.tc__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tc__call code,
.tc__note code {
  padding: 2px 8px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 14px;
  overflow-wrap: anywhere;
}

.tc__note code {
  padding: 1px 6px;
  font-size: 12px;
}

.tc__fold {
  font-size: 13px;
}

.tc__fold summary {
  color: var(--hg-ink-2);
  cursor: pointer;
}

.tc__fold summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

/* 字号、行高写在 pre 上：行框按 pre 的行高排，只写在 code 上压不紧 */
.tc pre {
  margin: 8px 0 0;
  padding: 10px 12px;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 12px;
  line-height: 1.6;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.tc pre code {
  font: inherit;
}

/* 源码按读者的路线显示：默认 HIP，属性是 triton 时反过来（同 RouteBlock） */
.tc__route[data-route='triton'],
html[data-hg-route='triton'] .tc__route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .tc__route[data-route='triton'] {
  display: block;
}

/* ---------- 一步一行 ---------- */

.tc__steps {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.tc__step {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 4px 10px;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.tc__num {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.tc__name {
  display: flex;
  flex-direction: column;
  min-width: 0;
  font-size: 14px;
}

.tc__does {
  color: var(--hg-ink-3);
  font-size: 12px;
}

.tc__state {
  font-size: 14px;
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
}

.tc__step.is-pass .tc__state {
  color: var(--hg-accent-ink);
}

.tc__step.is-fail {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.tc__step.is-fail .tc__state {
  color: var(--hg-error-ink);
}

.tc__step.is-skip {
  border-style: dashed;
  background: transparent;
}

.tc__step.is-skip .tc__name,
.tc__step.is-skip .tc__state {
  color: var(--hg-ink-3);
  font-weight: 400;
}

@media (max-width: 520px) {
  .tc {
    padding: 16px;
  }

  .tc__step {
    grid-template-columns: 22px minmax(0, 1fr);
  }

  .tc__state {
    grid-column: 2;
    text-align: left;
  }
}

.tc__readout {
  min-height: 1.6em;
  font-size: 15px;
  font-weight: 600;
}

/* ---------- 观察 ---------- */

.tc__obs {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 12px 14px;
  border-left: 3px solid var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.tc__obs-head {
  font-size: 14px;
  font-weight: 700;
}

.tc__obs pre {
  margin: 0;
}

.tc__note {
  color: var(--hg-ink-2);
  font-size: 13px;
}
</style>
