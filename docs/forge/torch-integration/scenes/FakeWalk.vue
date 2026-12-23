<script setup lang="ts">
/**
 * 2-11 原理「假 Tensor 走到你的算子」（关卡自己的 scenes，不用登记组件）：torch.compile、torch.export 运行之前，
 * 先拿假 Tensor 把模型走一遍。route 定哪条路线，放在对应的 RouteBlock 里。
 *
 * 旋钮选一种注册写法（HIP：fake 里返回什么；Triton：怎么注册、kernel 怎么启动），默认是探索二的样子：还没有 fake。
 * 下面是模型的第一块，输入是 Notebook 的 h，每一步写出假结果的形状（integration.ts 的 fakeWalk），停下的那一步写报错；
 * 再写 hg.check_op 会报什么，最后按「现象 + 原因 + 怎么改」解释（03 第 4 节），报错原文放进折叠块。
 * 每种写法的结果在 CPU 上用 torch 2.15.0 跑过；Triton 不套 wrap_triton 那一种的报错原文是参考记录（RX 9070 XT、torch 2.13.0）里 hg.check_op 打印的。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import type { Route } from '../../route-advanced/launch.ts'
import {
  HIP_FAKES, TRITON_FAKES, WALK_INPUT, WALK_STEPS, contiguousStride, fakeWalk, shapeText, type FakeCase,
} from '../integration.ts'

const props = defineProps<{ route: Route }>()

const titleId = `${useId()}-title`
const NUMS = '①②③④⑤'

const cases = computed<readonly FakeCase[]>(() => (props.route === 'hip' ? HIP_FAKES : TRITON_FAKES))
const options = computed(() => cases.value.map((c) => ({ value: c.key, label: c.label })))
const caseKey = ref<string>((props.route === 'hip' ? HIP_FAKES : TRITON_FAKES)[0].key)
const current = computed(() => cases.value.find((c) => c.key === caseKey.value) ?? cases.value[0])
const walk = computed(() => fakeWalk(current.value.norm))

const steps = computed(() => WALK_STEPS.map((s, i) => {
  const row = walk.value.rows[i]
  const status = !row ? 'skip' : row.error ? 'error' : 'ok'
  return { ...s, num: NUMS[i], status, row }
}))

const INPUT = `${shapeText(WALK_INPUT)} · float32 · cuda`
const STRIDE = shapeText(contiguousStride(WALK_INPUT))

interface Explain {
  seen: string
  why: string
  fix: string | null
}

const EXPLAIN: Readonly<Record<string, Explain>> = {
  none: {
    seen: '走到 Norm 就停了：PyTorch 不知道 hello::rms_norm 的结果长什么样。',
    why: '%%hip 编出来的扩展是机器码，PyTorch 看不进去；拿着假 Tensor，又不能真的运行 kernel。',
    fix: '用 register_fake 注册一个函数：拿到假的 x、w，只交代结果长什么样。',
  },
  ellipsis: {
    seen: '走到 Norm 就停了：fake 返回的不是 Tensor。',
    why: '... 是 Python 的省略号，PyTorch 没法把它当成结果。',
    fix: '返回一个形状、类型、设备、步长都和真结果一样的空 Tensor。',
  },
  alias: {
    seen: '五步都走完了，形状也都对，opcheck 还是没过。',
    why: '真的 rms_norm 返回新的 Tensor，fake 却说结果就是输入 x 本身。opcheck 拿真 Tensor 跑一遍、假 Tensor 走一遍，两边一比，别名对不上；照着错的说法搭出来的计算图，也可能算错。',
    fix: '返回新的 Tensor，不要返回输入。',
  },
  'drop-dim': {
    seen: 'Norm 这一步没报错，up、GELU、down 也走过去了，到加回残差才报错。',
    why: `fake 少了最后一维。h 的 token 数和每个 token 的维数都是 ${WALK_INPUT[2]}，少一维的 (16, 1024) 正好乘得上 up 的权重，错的形状一路往下传。`,
    fix: '形状照真结果写。opcheck 拿假结果和真结果逐项比，在 Norm 这一步就查得出来。',
  },
  'empty-like': {
    seen: `五步都走完了：Norm 拿到形状 ${shapeText(WALK_INPUT)}、步长 ${STRIDE} 的假 Tensor，和真结果一样。`,
    why: 'torch.empty_like(x) 在假 Tensor 上照常运行：给出形状、类型、设备、步长都和 x 一样的新 Tensor，不分配显存，也不碰数据。',
    fix: null,
  },
  custom: {
    seen: '走到 Norm 就停了：PyTorch 不知道 hello::rms_norm 的结果长什么样。',
    why: 'custom_op 注册的算子，torch.compile、torch.export 从不看进去（PyTorch 文档原话是 opaque），只能靠 fake 交代结果的样子。',
    fix: 'Triton 不用另写 fake：注册换成 torch.library.triton_op，PyTorch 拿同一个函数走假 Tensor。',
  },
  raw: {
    seen: '走进 Norm 里面，到启动 kernel 的那一行停了。',
    why: 'triton_op 让 PyTorch 拿函数本身走假 Tensor：torch.empty_like(x) 照常得到假的 out。可 kernel 没套 wrap_triton，Triton 就真去启动它，要取 x 的数据地址，假 Tensor 没有数据。',
    fix: '启动 kernel 那一行套上 torch.library.wrap_triton。',
  },
  wrapped: {
    seen: `五步都走完了：Norm 拿到形状 ${shapeText(WALK_INPUT)} 的假 Tensor，和真结果一样。`,
    why: 'torch.empty_like(x) 得到假的 out；wrap_triton 包着的启动在假 Tensor 上不运行 kernel，函数照常返回 out。torch.compile 还看得进 kernel 里面。',
    fix: null,
  },
}

const explain = computed(() => EXPLAIN[current.value.key])
const failed = computed(() => current.value.failed)
/** 报错原文：opcheck 那一条，加上走模型时报的那一条（两条不一样时）。 */
const originals = computed(() => {
  const lines: string[] = []
  const f = failed.value
  if (f?.verbatim) lines.push(`opcheck 的 ${f.test}：${f.message}`)
  const stop = walk.value.rows.find((r) => r.error)
  if (stop?.error && stop.verbatim && stop.error !== f?.message) lines.push(`走到 ${stop.step}：${stop.error}`)
  return lines
})

/** 读屏也念得出换了哪一种：先说写法，再说走到哪。 */
const summary = computed(() => {
  const w = walk.value
  const head = `${current.value.label}：`
  if (w.stoppedAt) {
    const index = WALK_STEPS.findIndex((s) => s.step === w.stoppedAt)
    return `${head}走到第 ${index + 1} 步 ${WALK_STEPS[index].code} 停下，后面都没走到。`
  }
  return head + (w.alias ? '第一块走完了，可 Norm 的假结果是输入本身。' : '第一块走完了，后面三块和最后的 Norm 一样走。')
})
</script>

<template>
  <section class="fw" :aria-labelledby="titleId">
    <header class="fw__head">
      <span class="fw__eyebrow" aria-hidden="true">FAKE</span>
      <strong :id="titleId" class="fw__title">假 Tensor 走一遍模型</strong>
      <span class="fw__tag">{{ route === 'hip' ? 'CPU 上用 torch 2.15 跑过' : 'CPU 上用 torch 2.15 跑过，不套 wrap_triton 那条是真卡上的原文' }}</span>
    </header>
    <p class="fw__rules">
      每一步只算结果的形状、类型、设备，不碰数据。下面是模型的第一块，输入是 Notebook 的 h。换一种{{ route === 'hip' ? ' fake 的写法' : '注册的写法' }}，看它走到哪一步。
    </p>

    <div class="fw__knobs">
      <Knob :label="route === 'hip' ? 'fake 里返回什么' : '怎么注册'" :options="options" v-model="caseKey" />
    </div>

    <p class="fw__code"><code translate="no">{{ current.code }}</code></p>

    <ol class="fw__walk">
      <li class="fw__step is-input">
        <span class="fw__num" aria-hidden="true">h</span>
        <span class="fw__name">输入</span>
        <code class="fw__shape" translate="no">FakeTensor {{ INPUT }}</code>
      </li>
      <li v-for="s in steps" :key="s.step" class="fw__step" :class="`is-${s.status}`">
        <span class="fw__num" aria-hidden="true">{{ s.num }}</span>
        <span class="fw__name"><code translate="no">{{ s.code }}</code> <span class="fw__op">{{ s.op }}</span></span>
        <span v-if="s.status === 'ok'" class="fw__shape">
          → <code translate="no">{{ shapeText(s.row!.shape!) }}</code>
          <span v-if="s.step === 'norm' && walk.alias" class="fw__alias">就是输入 h 本身</span>
        </span>
        <span v-else-if="s.status === 'error'" class="fw__shape"><span aria-hidden="true">✗</span> 在这里报错</span>
        <span v-else class="fw__shape">没走到</span>
      </li>
    </ol>

    <p class="fw__readout" aria-live="polite">{{ summary }}</p>

    <p class="fw__check" :class="failed ? 'is-fail' : 'is-pass'">
      <span aria-hidden="true">{{ failed ? '✗' : '✓' }}</span>
      hg.check_op：<template v-if="failed">opcheck 的 {{ failed.test }} 没过{{ failed.verbatim ? '' : `（${failed.message}）` }}</template><template v-else>opcheck 四项都过，再和参考答案比</template>
    </p>

    <dl class="fw__explain">
      <div>
        <dt>现象</dt>
        <dd>{{ explain.seen }}</dd>
      </div>
      <div>
        <dt>原因</dt>
        <dd>{{ explain.why }}</dd>
      </div>
      <div v-if="explain.fix">
        <dt>怎么改</dt>
        <dd>{{ explain.fix }}</dd>
      </div>
    </dl>

    <details v-if="originals.length" class="fw__raw">
      <summary>报错原文</summary>
      <pre translate="no"><code v-for="line in originals" :key="line">{{ line }}
</code></pre>
    </details>
  </section>
</template>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-7 到 2-10 的场景；「现象 + 原因 + 怎么改」同 2-6 的 LaunchCheck。 */
.fw {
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

.fw__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.fw__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.fw__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.fw__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.fw__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.fw__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fw__code {
  margin: 0;
  overflow-wrap: anywhere;
}

.fw__code code,
.fw__step code {
  padding: 1px 6px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.fw__code code {
  padding: 2px 8px;
  font-size: 14px;
}

/* ---------- 走一遍：一步一行 ---------- */

.fw__walk {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.fw__step {
  display: grid;
  grid-template-columns: 22px minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 4px 10px;
  margin: 0;
  padding: 8px 12px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.fw__num {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.fw__name {
  min-width: 0;
  font-size: 14px;
}

.fw__op {
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.fw__shape {
  font-size: 14px;
  font-weight: 600;
  text-align: right;
  overflow-wrap: anywhere;
}

.fw__alias {
  display: block;
  color: var(--hg-amber-ink);
  font-size: 12px;
}

.fw__step.is-input {
  border-style: dashed;
}

.fw__step.is-input .fw__shape {
  font-weight: 400;
}

.fw__step.is-error {
  border-color: var(--hg-error);
  background: var(--hg-error-soft);
}

.fw__step.is-error .fw__shape {
  color: var(--hg-error-ink);
}

.fw__step.is-skip {
  border-style: dashed;
  background: transparent;
}

.fw__step.is-skip .fw__name,
.fw__step.is-skip .fw__shape {
  color: var(--hg-ink-3);
  font-weight: 400;
}

@media (max-width: 520px) {
  .fw__step {
    grid-template-columns: 22px minmax(0, 1fr);
  }

  .fw__shape {
    grid-column: 2;
    text-align: left;
  }
}

.fw__readout {
  min-height: 1.6em;
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.fw__check {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
  overflow-wrap: anywhere;
}

.fw__check.is-pass {
  color: var(--hg-accent-ink);
}

.fw__check.is-fail {
  color: var(--hg-error-ink);
}

.fw__explain {
  display: flex;
  flex-direction: column;
  gap: 6px;
  margin: 0;
  padding: 12px 14px;
  border-left: 3px solid var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.fw__explain div {
  display: grid;
  grid-template-columns: 4.5em minmax(0, 1fr);
  gap: 8px;
}

.fw__explain dt {
  color: var(--hg-ink-2);
  font-size: 14px;
  font-weight: 700;
}

.fw__explain dd {
  margin: 0;
  font-size: 14px;
  overflow-wrap: anywhere;
}

.fw__raw {
  font-size: 13px;
}

.fw__raw summary {
  color: var(--hg-ink-2);
  cursor: pointer;
}

.fw__raw summary:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.fw__raw pre {
  margin: 8px 0 0;
  padding: 10px 12px;
  overflow-x: auto;
  border-radius: var(--hg-radius-control);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}

.fw__raw code {
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

@media (max-width: 520px) {
  .fw {
    padding: 16px;
  }
}
</style>
