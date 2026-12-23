<script setup lang="ts">
/**
 * 2-11 探索一、二「PyTorch 看见了什么」（关卡自己的 scenes，不用登记组件）：同一个 RMSNorm 三种调用法，
 * profiler 把 kernel 记在谁名下，读写字节计数器数不数得到。
 *
 * modes 定旋钮上有哪几种（探索一比 F.rms_norm 和直接调用，探索二比直接调用和注册以后），initial 是默认选哪种。
 * 调用路径一步一格：这一行 → 算子分派 → 谁来算 → GPU 上的 kernel；直接调用不经过算子分派，那一格是虚线。
 * kernel 表同 hg.trace 打印的前三列；计数器那一格同 hg.traffic（数在 integration.ts 的 callInfo）。
 * kernel 名两条路线不一样（rms_one、rms_one_kernel），两种都渲染出来，显示哪个由 <html data-hg-route> 上的 CSS 决定，
 * 同 RouteBlock，水合前后一致。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import { ratioText, trafficBytes } from '../../fusion/fusion.ts'
import { CALL_MODES, X_SHAPE, callInfo, type CallMode } from '../integration.ts'

const props = withDefaults(defineProps<{
  /** 旋钮上有哪几种调用。 */
  modes?: readonly CallMode[]
  /** 默认选哪种。 */
  initial?: CallMode
  title?: string
}>(), { modes: () => CALL_MODES, initial: undefined, title: 'PyTorch 看见了什么' })

const titleId = `${useId()}-title`
const LABELS: Readonly<Record<CallMode, string>> = {
  torch: 'F.rms_norm',
  direct: '直接调用 rms_one',
  op: '注册以后',
}
const options = computed(() => props.modes.map((mode) => ({ value: mode, label: LABELS[mode] })))
const mode = ref<CallMode>(props.initial ?? props.modes[0])
const info = computed(() => callInfo(mode.value))
const SHAPE = `${X_SHAPE.rows} × ${X_SHAPE.cols}`

const IMPL_TEXT: Readonly<Record<CallMode, string>> = {
  torch: 'PyTorch 自带的实现：GPU 上交给 aten::_fused_rms_norm',
  direct: 'rms_one：HIP 版是 %%hip 编出来的扩展，Triton 版是启动函数',
  op: '你注册的函数 rms_norm，里面照旧调用 rms_one',
}

const traffic = computed(() => {
  const t = info.value.traffic
  if (!t) return null
  const writes = info.value.mode === 'torch' ? '写 y 和每行一个 rstd' : '写结果'
  return { op: t.line.ops[0].op, text: `读 x、w，${writes}`, total: trafficBytes(t.total), ratio: ratioText(t.ratio) }
})

const readout = computed(() => {
  switch (mode.value) {
    case 'torch':
      return 'F.rms_norm 经过算子分派：aten::rms_norm 在 GPU 上交给 _fused_rms_norm，它启动的 kernel 记在 aten::rms_norm 名下。'
        + '计数器也数得到，比最少要搬的只多写每行一个 rstd。'
    case 'direct':
      return 'rms_one 不经过算子分派：kernel 照样启动、照样算对，profiler 也记下了它在 GPU 上用了多久，可它不属于任何算子，'
        + '「算子」一列是「—」。计数器只看见 empty_like 分配了 out，kernel 读写了多少，它数不到。'
    case 'op':
      return '注册以后，调用先经过算子分派，再交给你注册的函数，里面照旧调用 rms_one。GPU 上还是同一个 kernel，'
        + '现在记在 hello::rms_norm 名下；计数器也数得到：读 x、w，写结果，正好是最少要搬的。'
  }
})
</script>

<template>
  <section class="ol" :aria-labelledby="titleId">
    <header class="ol__head">
      <span class="ol__eyebrow" aria-hidden="true">TRACE</span>
      <strong :id="titleId" class="ol__title">{{ title }}</strong>
      <span class="ol__tag">按 hg.trace 的规则画</span>
    </header>
    <p class="ol__rules">
      x 是 {{ SHAPE }} 的 FP32。profiler 把 kernel 记在启动它的那个算子名下，读写字节计数器也按算子数。换一种调用，看它们各记下了什么。
    </p>

    <div class="ol__knobs">
      <Knob label="怎么调用" :options="options" v-model="mode" />
    </div>

    <p class="ol__code"><code translate="no">{{ info.code }}</code></p>

    <ol class="ol__path" aria-label="调用路径">
      <li class="ol__step">
        <span class="ol__label">这一行</span>
        <span class="ol__what">Python 调用</span>
      </li>
      <li class="ol__step" :class="{ 'is-skipped': !info.owner }">
        <span class="ol__label">算子分派</span>
        <code v-if="info.owner" translate="no">{{ info.owner }}</code>
        <span v-else class="ol__what">没经过：PyTorch 不知道这一步</span>
      </li>
      <li class="ol__step">
        <span class="ol__label">谁来算</span>
        <span class="ol__what">{{ IMPL_TEXT[info.mode] }}</span>
      </li>
      <li class="ol__step">
        <span class="ol__label">GPU 上的 kernel</span>
        <code translate="no"><span class="ol-route" data-route="hip">{{ info.kernel.hip }}</span><span class="ol-route" data-route="triton">{{ info.kernel.triton }}</span></code>
      </li>
    </ol>

    <div class="ol__panels">
      <section class="ol__panel" :aria-labelledby="`${titleId}-trace`">
        <h4 :id="`${titleId}-trace`" class="ol__panel-title">profiler：kernel 记在谁名下</h4>
        <table class="ol__table">
          <thead>
            <tr>
              <th scope="col">#</th>
              <th scope="col">算子</th>
              <th scope="col">kernel</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>1</td>
              <td :class="{ 'is-none': !info.owner }"><code translate="no">{{ info.owner ?? '—' }}</code></td>
              <td>
                <code translate="no"><span class="ol-route" data-route="hip">{{ info.kernel.hip }}</span><span class="ol-route" data-route="triton">{{ info.kernel.triton }}</span></code>
              </td>
            </tr>
          </tbody>
        </table>
        <p class="ol__small">CPU 上记下的算子：<code v-for="op in info.topOps" :key="op" translate="no">{{ op }}</code></p>
      </section>

      <section class="ol__panel" :class="{ 'is-blind': !traffic }" :aria-labelledby="`${titleId}-traffic`">
        <h4 :id="`${titleId}-traffic`" class="ol__panel-title">读写字节计数器：数得到吗</h4>
        <template v-if="traffic">
          <p class="ol__verdict"><span aria-hidden="true">✓</span> 数得到</p>
          <p class="ol__small"><code translate="no">{{ traffic.op }}</code>：{{ traffic.text }}，一共 {{ traffic.total }}，是最少要搬的 {{ traffic.ratio }} 倍。</p>
        </template>
        <template v-else>
          <p class="ol__verdict"><span aria-hidden="true">✗</span> 看不见</p>
          <p class="ol__small">它只看得见 PyTorch 的算子。out 由 empty_like 分配，后来没有算子写过它：hg.traffic 会标出「有计数器看不见的读写」。</p>
        </template>
      </section>
    </div>

    <p class="ol__readout" aria-live="polite">{{ readout }}</p>
    <p class="ol__note">
      示意：表里只画这一行的 kernel，耗时要在 Notebook 里量。F.rms_norm 的 kernel 名和「GPU 上是一个 _fused_rms_norm」按 PyTorch v2.9.0 的源码写；参考记录（RX 9070 XT、PyTorch 2.13.0）里 hg.trace 记下的也是 aten::rms_norm 启动的 vectorized_layer_norm_kernel。
    </p>
  </section>
</template>

<style>
/* kernel 名按路线显示：默认（服务端渲染、偏好是 HIP）显示 HIP 的，属性是 triton 时反过来（同 RouteBlock、LabCard）。 */
.ol-route[data-route='triton'],
html[data-hg-route='triton'] .ol-route[data-route='hip'] {
  display: none;
}

html[data-hg-route='triton'] .ol-route[data-route='triton'] {
  display: inline;
}
</style>

<style scoped>
/* 卡片、眉标、标签、旋钮区同 2-7 到 2-10 的场景。 */
.ol {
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

.ol__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.ol__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.ol__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.ol__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.ol__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.ol__knobs {
  display: flex;
  flex-wrap: wrap;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ol__code {
  margin: 0;
  overflow-wrap: anywhere;
}

.ol__code code,
.ol__step code,
.ol__table code,
.ol__small code {
  padding: 1px 6px;
  border-radius: var(--hg-radius-tag);
  background: var(--hg-code-bg);
  color: var(--hg-code-ink);
  font-family: var(--hg-font-mono);
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ol__code code {
  padding: 2px 8px;
  font-size: 14px;
}

/* ---------- 调用路径：宽屏一排四格，窄屏一格一行 ---------- */

.ol__path {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.ol__step {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
  margin: 0;
  padding: 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ol__label {
  color: var(--hg-ink-3);
  font-size: 12px;
  font-weight: 700;
}

.ol__what {
  font-size: 13px;
  overflow-wrap: anywhere;
}

.ol__step code {
  align-self: flex-start;
}

/* 没经过算子分派：虚线、灰字，不只靠颜色。 */
.ol__step.is-skipped {
  border-style: dashed;
  background: transparent;
}

.ol__step.is-skipped .ol__what {
  color: var(--hg-error-ink);
  font-weight: 600;
}

@media (max-width: 640px) {
  .ol__path {
    grid-template-columns: minmax(0, 1fr);
  }
}

/* ---------- 两格：profiler、计数器 ---------- */

.ol__panels {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
}

@media (max-width: 640px) {
  .ol__panels {
    grid-template-columns: minmax(0, 1fr);
  }
}

.ol__panel {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
  padding: 12px 14px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.ol__panel.is-blind {
  border-style: dashed;
}

.ol__panel-title {
  margin: 0;
  font-size: 14px;
}

.ol__table {
  width: 100%;
  margin: 0;
  border-collapse: collapse;
  font-size: 13px;
}

.ol__table th,
.ol__table td {
  padding: 4px 6px;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
  text-align: left;
  vertical-align: top;
}

.ol__table th {
  color: var(--hg-ink-2);
  font-weight: 600;
}

.ol__table td.is-none code {
  background: var(--hg-error-soft);
  color: var(--hg-error-ink);
  font-weight: 700;
}

.ol__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 700;
}

.ol__panel:not(.is-blind) .ol__verdict {
  color: var(--hg-accent-ink);
}

.ol__panel.is-blind .ol__verdict {
  color: var(--hg-error-ink);
}

.ol__small {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

.ol__small code + code {
  margin-left: 4px;
}

.ol__readout {
  min-height: 4.8em;
  margin: 0;
  font-size: 15px;
}

.ol__note {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 13px;
}

@media (max-width: 520px) {
  .ol {
    padding: 16px;
  }
}
</style>
