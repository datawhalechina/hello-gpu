<script setup lang="ts">
/**
 * 3-1 的核心交互：RDNA4 微架构剖面图（关卡自己的 scenes，不用登记组件）。
 *
 * 三层（芯片 / WGP / SIMD）用 Knob 的分段选择切换；WGP、SIMD 两层的布局照 HC2025 第 5 页的框图重画，芯片一层照
 * 第 3、16 页，只画和计算有关的部件，位置和大小都是示意。每个部件是一个按钮（单选组），点一下，旁边（窄屏是下面）
 * 写出它管什么、参数和出处、用到它的指令；WGP、SIMD 可以接着「剖开」。部件、文字和参数都来自 microarch.ts，
 * 参数在 hardware.json（09 第 4 节）。
 * 同一个部件画了几份（四条 SIMD、两块 L0……）时，只有第一份是按钮，其余几份跟着一起亮，鼠标点哪一份都一样。
 * 键盘：Tab 进图（只有选中的那个在 Tab 顺序里），方向键换部件，Home / End 跳到两端。
 */
import { computed, nextTick, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import Knob from '@kit/Knob.vue'
import { isPublished, stageById, stageHref } from '@course/outline.ts'
import { formatParam } from '@course/hardware.ts'
import { BOOK, KINDS, LEVELS, N, factsOf, partsAt, stepPart, type Level } from '../microarch.ts'

const uid = useId()
const titleId = `${uid}-title`
const root = ref<HTMLElement | null>(null)

const fmt = (key: string) => formatParam(BOOK.params[key])
const LANES = Array.from({ length: N.lanes }, (_, i) => i)
const TLU = Array.from({ length: Number(BOOK.params.tluPerSimd.value) }, (_, i) => i)
const ENGINES = Array.from({ length: N.shaderEngines }, (_, i) => i)
const WGPS_PER_ENGINE = Array.from({ length: N.wgpsPerEngine }, (_, i) => i)
const CUS = Array.from({ length: N.cusPerWgp }, (_, i) => i)
const SIMDS_PER_CU = Array.from({ length: N.simdsPerCu }, (_, i) => i)

const level = ref<Level>('chip')
/** 每层各记一个选中的部件：换层再回来，还是刚才那个。 */
const picked = ref<Record<Level, string>>({ chip: 'wgp', wgp: 'simd', simd: 'vgpr' })

const parts = computed(() => partsAt(level.value))
const part = computed(() => parts.value.find((p) => p.id === picked.value[level.value]) ?? parts.value[0])
const facts = computed(() => factsOf(part.value))
const kinds = computed(() => KINDS.filter((k) => parts.value.some((p) => p.kind === k.value)))
const kindById = computed<Record<string, string>>(() => Object.fromEntries(parts.value.map((p) => [p.id, p.kind])))

const more = computed(() => {
  const stage = part.value.more ? stageById(part.value.more) : undefined
  if (!stage) return null
  return { text: `${stage.code}「${stage.title}」`, href: isPublished(stage) ? withBase(stageHref(stage)) : '' }
})

const frame = computed(() => {
  if (level.value === 'chip') return `芯片：${BOOK.name}`
  if (level.value === 'wgp') return `一个 WGP（芯片上 ${N.wgps} 个）：${N.cusPerWgp} 个 CU、${N.simdsPerWgp} 条 SIMD`
  return `一条 SIMD（一个 WGP 里 ${N.simdsPerWgp} 条）`
})

function choose(id: string) {
  picked.value = { ...picked.value, [level.value]: id }
}

/** 单选组的第一份按钮：方向键换部件以后，焦点跟过去。 */
function focusPicked() {
  root.value?.querySelector<HTMLElement>(`[role="radio"][data-part="${picked.value[level.value]}"]`)?.focus()
}

function onKey(event: KeyboardEvent) {
  if (!['ArrowRight', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'Home', 'End'].includes(event.key)) return
  event.preventDefault()
  choose(stepPart(level.value, picked.value[level.value], event.key))
  nextTick(focusPicked)
}

/** 「剖开」：换到下一层，焦点放到那一层选中的部件上。 */
function zoomTo(next: Level) {
  level.value = next
  nextTick(focusPicked)
}

/** 部件的第一份：单选按钮。 */
function radio(id: string) {
  const on = picked.value[level.value] === id
  return {
    role: 'radio',
    type: 'button',
    'aria-checked': on ? 'true' : 'false',
    tabindex: on ? 0 : -1,
    'data-part': id,
    class: ['mc-part', `k-${kindById.value[id]}`, { 'is-on': on }],
    onClick: () => choose(id),
  }
}

/** 部件的其余几份：只是画，读屏软件跳过；鼠标点了等于点第一份。 */
function copy(id: string) {
  return {
    'aria-hidden': 'true',
    'data-copy': id,
    class: ['mc-part', 'is-copy', `k-${kindById.value[id]}`, { 'is-on': picked.value[level.value] === id }],
    onClick: () => choose(id),
  }
}
</script>

<template>
  <section ref="root" class="mc" :aria-labelledby="titleId">
    <header class="mc__head">
      <span class="mc__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="mc__title">RDNA4 微架构剖面图</strong>
      <span class="mc__tag">示意图 · 参数出自官方资料</span>
    </header>

    <Knob label="剖到哪一层" :options="LEVELS" v-model="level" />

    <div class="mc__body">
      <div class="mc__diagram">
        <p class="mc__frame">{{ frame }}</p>

        <!-- 芯片：着色器引擎（里面一格格是 WGP）、L2、Infinity Cache 在芯片上，显存在芯片外面。 -->
        <div v-if="level === 'chip'" class="mc-chip" role="radiogroup" aria-label="芯片上的部件" @keydown="onKey">
          <div class="mc-chip__die">
            <button v-bind="radio('engine')">
              <span class="mc-part__name">着色器引擎 ×{{ N.shaderEngines }}</span>
              <span class="mc-engines" aria-hidden="true">
                <span v-for="e in ENGINES" :key="e" class="mc-engines__one">
                  <i v-for="w in WGPS_PER_ENGINE" :key="w" />
                </span>
              </span>
            </button>
            <button v-bind="radio('wgp')">
              <span class="mc-part__name">WGP ×{{ N.wgps }}</span>
              <span class="mc-part__value">每个 {{ N.cusPerWgp }} 个 CU</span>
            </button>
            <button v-bind="radio('l2')">
              <span class="mc-part__name">L2 缓存</span>
              <span class="mc-part__value">{{ fmt('l2Cache') }}</span>
            </button>
            <button v-bind="radio('infinity')">
              <span class="mc-part__name">Infinity Cache</span>
              <span class="mc-part__value">{{ fmt('infinityCache') }}</span>
            </button>
          </div>
          <p class="mc-chip__edge" aria-hidden="true">芯片外面</p>
          <button v-bind="radio('vram')">
            <span class="mc-part__name">显存</span>
            <span class="mc-part__value">{{ fmt('vramSize') }} {{ fmt('vramType') }}</span>
          </button>
        </div>

        <!-- WGP：上下两个 CU（各两条 SIMD、一个读写单元、一块 L0），中间合用的指令缓存、标量缓存和 LDS。 -->
        <div v-else-if="level === 'wgp'" class="mc-wgp" role="radiogroup" aria-label="WGP 里的部件" @keydown="onKey">
          <div class="mc-wgp__cus">
            <div v-for="c in CUS" :key="c" class="mc-cu">
              <button v-if="c === 0" v-bind="radio('cu')"><span class="mc-part__name">CU {{ c }}</span></button>
              <div v-else v-bind="copy('cu')"><span class="mc-part__name">CU {{ c }}</span></div>
              <div class="mc-cu__simds">
                <template v-for="s in SIMDS_PER_CU" :key="s">
                  <button v-if="c === 0 && s === 0" v-bind="radio('simd')">
                    <span class="mc-part__name">SIMD {{ c * N.simdsPerCu + s }}</span>
                    <span class="mc-part__value">{{ N.lanes }} lane</span>
                  </button>
                  <div v-else v-bind="copy('simd')">
                    <span class="mc-part__name">SIMD {{ c * N.simdsPerCu + s }}</span>
                    <span class="mc-part__value">{{ N.lanes }} lane</span>
                  </div>
                </template>
              </div>
              <div class="mc-cu__mem">
                <button v-if="c === 0" v-bind="radio('lsu')"><span class="mc-part__name">读写单元</span></button>
                <div v-else v-bind="copy('lsu')"><span class="mc-part__name">读写单元</span></div>
                <button v-if="c === 0" v-bind="radio('l0')">
                  <span class="mc-part__name">L0</span><span class="mc-part__value">{{ fmt('l0PerCu') }}</span>
                </button>
                <div v-else v-bind="copy('l0')">
                  <span class="mc-part__name">L0</span><span class="mc-part__value">{{ fmt('l0PerCu') }}</span>
                </div>
              </div>
            </div>
          </div>
          <div class="mc-wgp__shared">
            <button v-bind="radio('icache')">
              <span class="mc-part__name">指令缓存</span><span class="mc-part__value">{{ fmt('instructionCache') }}</span>
            </button>
            <button v-bind="radio('scache')">
              <span class="mc-part__name">标量缓存</span><span class="mc-part__value">{{ fmt('scalarCache') }}</span>
            </button>
            <button v-bind="radio('lds')">
              <span class="mc-part__name">LDS</span><span class="mc-part__value">{{ fmt('ldsPerWgp') }}</span>
            </button>
          </div>
        </div>

        <!-- SIMD：调度器在上；左边是向量那一侧（VGPR、两排 ALU、超越函数单元、矩阵单元），右边是标量那一侧。 -->
        <div v-else class="mc-simd" role="radiogroup" aria-label="SIMD 里的部件" @keydown="onKey">
          <button v-bind="radio('scheduler')"><span class="mc-part__name">调度器</span></button>
          <div class="mc-simd__sides">
            <div class="mc-simd__vector">
              <button v-bind="radio('vgpr')">
                <span class="mc-part__name">VGPR</span><span class="mc-part__value">{{ fmt('vgprPerSimd') }}</span>
              </button>
              <button v-bind="radio('valu')">
                <span class="mc-part__name">向量 ALU · FMA</span><span class="mc-part__value">{{ fmt('valuFma') }}</span>
                <span class="mc-lanes" aria-hidden="true"><i v-for="l in LANES" :key="l" /></span>
              </button>
              <button v-bind="radio('valu2')">
                <span class="mc-part__name">向量 ALU · FMA/INT</span><span class="mc-part__value">{{ fmt('valuFmaInt') }}</span>
                <span class="mc-lanes" aria-hidden="true"><i v-for="l in LANES" :key="l" /></span>
              </button>
              <button v-bind="radio('tlu')">
                <span class="mc-part__name">超越函数单元</span><span class="mc-part__value">{{ fmt('tluPerSimd') }}</span>
                <span class="mc-lanes is-tlu" aria-hidden="true"><i v-for="l in TLU" :key="l" /></span>
              </button>
              <button v-bind="radio('matrix')"><span class="mc-part__name">矩阵单元</span></button>
            </div>
            <div class="mc-simd__scalar">
              <button v-bind="radio('sgpr')">
                <span class="mc-part__name">SGPR</span><span class="mc-part__value">{{ fmt('sgprPerSimd') }}</span>
              </button>
              <button v-bind="radio('salu')"><span class="mc-part__name">标量单元</span></button>
            </div>
          </div>
        </div>

        <p class="mc__legend" aria-hidden="true">
          <span v-for="k in kinds" :key="k.value" class="mc__key"><span class="mc__swatch" :class="`k-${k.value}`" />{{ k.label }}</span>
        </p>
      </div>

      <div class="mc__detail" :aria-labelledby="`${uid}-name`" role="region">
        <div aria-live="polite">
          <p class="mc__en">{{ part.en }}</p>
          <h4 :id="`${uid}-name`" class="mc__name">{{ part.name }}</h4>
          <p class="mc__role">{{ part.role }}</p>
        </div>
        <dl v-if="facts.length" class="mc__facts">
          <div v-for="f in facts" :key="f.key" class="mc__fact">
            <dt>{{ f.label }}</dt>
            <dd>{{ f.text }}</dd>
          </div>
        </dl>
        <ul v-if="part.derived?.length" class="mc__derived">
          <li v-for="d in part.derived" :key="d.label">
            <span class="mc__badge">推算</span>{{ d.label }}：<strong>{{ d.text }}</strong>（{{ d.how }}）
          </li>
        </ul>
        <p v-if="!facts.length && !part.derived?.length" class="mc__none">官方资料里没有给它的数，这里只写它管什么。</p>
        <p v-if="part.instrs.length" class="mc__instrs">
          用到它的指令（举例）：<template v-for="(op, i) in part.instrs" :key="op"><template v-if="i">、</template><code>{{ op }}</code></template>
        </p>
        <details v-if="facts.length" class="mc__sources">
          <summary>这些数从哪来</summary>
          <ul>
            <li v-for="f in facts" :key="f.key">
              {{ f.label }}：<a v-if="f.url" :href="f.url" target="_blank" rel="noopener">{{ f.from }}</a>，{{ f.where }}
            </li>
          </ul>
        </details>
        <p v-if="more" class="mc__more">
          细讲在 <a v-if="more.href" :href="more.href">{{ more.text }}</a><template v-else>{{ more.text }}（还没上线）</template>。
        </p>
        <button v-if="part.zoom" type="button" class="mc__button" @click="zoomTo(part.zoom)">剖开 {{ part.name }}</button>
      </div>
    </div>

    <p class="mc__foot">图里只画了和计算有关的部件，位置和大小比例都是示意，不是芯片的真实版图。只用键盘时：Tab 进到图里，方向键换部件，选中的部件说明在旁边。</p>
  </section>
</template>

<style scoped>
.mc {
  container-type: inline-size;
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

.mc__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.mc__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.mc__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.mc__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

/* ---------- 图 + 说明：宽时左右，窄时上下 ---------- */

.mc__body {
  display: grid;
  gap: 16px;
}

@container (min-width: 660px) {
  .mc__body {
    grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
    align-items: start;
  }
}

.mc__diagram {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
  padding: 12px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
  background-image: var(--hg-dot-pattern);
  background-size: var(--hg-dot-gap) var(--hg-dot-gap);
}

.mc__frame {
  margin: 0;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

/* ---------- 部件：按大类配色（图例写着名字），选中的描边 ---------- */

.mc-part {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 8px;
  min-width: 0;
  padding: 8px 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-tag);
  background: var(--hg-surface-2);
  color: var(--hg-ink);
  font: inherit;
  font-size: 14px;
  text-align: left;
  cursor: pointer;
  transition: border-color var(--motion-fast) var(--motion-ease-out), background-color var(--motion-fast) var(--motion-ease-out);
}

.mc-part:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.mc-part__name {
  font-weight: 600;
}

.mc-part__value {
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.k-compute {
  border-color: var(--hg-accent);
  background: color-mix(in srgb, var(--hg-accent) 10%, var(--hg-surface));
}

.k-register {
  border-color: var(--hg-violet);
  background: color-mix(in srgb, var(--hg-violet) 12%, var(--hg-surface));
}

.k-memory {
  border-color: var(--hg-sky-ink);
  background: color-mix(in srgb, var(--hg-sky-ink) 10%, var(--hg-surface));
}

.k-control {
  border-style: dashed;
  border-color: var(--hg-ink-3);
}

.mc-part.is-on {
  box-shadow: 0 0 0 2px var(--hg-accent-ink);
}

.mc-part.is-copy {
  opacity: 0.85;
}

/* ---------- 芯片 ---------- */

.mc-chip {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.mc-chip__die {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  padding: 10px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
}

.mc-chip__die > :nth-child(-n + 2) {
  grid-column: 1 / -1;
}

.mc-chip__edge {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 12px;
  text-align: center;
}

.mc-engines {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 6px;
  width: 100%;
}

.mc-engines__one {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 3px;
  padding: 4px;
  border: var(--hg-border-width) dashed var(--hg-border-strong);
  border-radius: 4px;
}

.mc-engines__one i {
  height: 10px;
  border-radius: 2px;
  background: var(--hg-accent);
  opacity: 0.55;
}

/* ---------- WGP ---------- */

.mc-wgp {
  display: grid;
  gap: 8px;
}

@container (min-width: 420px) {
  .mc-wgp {
    grid-template-columns: minmax(0, 1fr) minmax(0, 9em);
  }
}

.mc-wgp__cus {
  display: flex;
  flex-direction: column;
  gap: 8px;
  min-width: 0;
}

.mc-cu {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-control);
}

.mc-cu__simds,
.mc-cu__mem {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 6px;
}

.mc-wgp__shared {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 6px;
}

@container (min-width: 420px) {
  .mc-wgp__shared {
    grid-template-columns: minmax(0, 1fr);
    grid-auto-rows: 1fr;
  }
}

/* ---------- SIMD ---------- */

.mc-simd {
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.mc-simd__sides {
  display: grid;
  grid-template-columns: minmax(0, 2fr) minmax(0, 1fr);
  gap: 6px;
}

.mc-simd__vector,
.mc-simd__scalar {
  display: flex;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.mc-simd__scalar > * {
  flex: 1 1 auto;
}

/* 一格一个 lane：两排各 32 格，超越函数单元 8 格，宽度对齐，看得出窄了多少。 */
.mc-lanes {
  display: grid;
  grid-template-columns: repeat(32, minmax(0, 1fr));
  gap: 1px;
  width: 100%;
}

.mc-lanes i {
  height: 6px;
  border-radius: 1px;
  background: var(--hg-accent);
  opacity: 0.6;
}

/* ---------- 图例 ---------- */

.mc__legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 12px;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 12px;
}

.mc__key {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}

/* 颜色由 k-* 给（和图上的部件同一套），这里只管大小：写在 k-* 后面的同级规则不能再设颜色，不然会盖掉它。 */
.mc__swatch {
  display: inline-block;
  width: 12px;
  height: 10px;
  border-width: var(--hg-border-width);
  border-style: solid;
  border-radius: 2px;
}

.mc__swatch.k-group {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface-2);
}

.mc__swatch.k-control {
  border-style: dashed;
}

/* ---------- 说明 ---------- */

.mc__detail {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
  font-size: 14px;
  line-height: 1.6;
}

.mc__en {
  margin: 0;
  color: var(--hg-ink-3);
  font-family: var(--hg-font-mono);
  font-size: 12px;
}

.mc__name {
  margin: 0;
  font-family: var(--hg-font-display);
  font-size: 18px;
}

.mc__role,
.mc__none,
.mc__instrs,
.mc__more {
  margin: 0;
  color: var(--hg-ink-2);
}

.mc__facts {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
}

.mc__fact {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0 12px;
  padding: 4px 0;
  border-bottom: var(--hg-border-width) solid var(--hg-border);
}

.mc__fact dt {
  color: var(--hg-ink-2);
}

.mc__fact dd {
  margin: 0;
  font-family: var(--hg-font-mono);
  font-weight: 700;
}

.mc__derived {
  margin: 0;
  padding: 0;
  list-style: none;
  color: var(--hg-ink-2);
}

.mc__derived li {
  margin: 0 0 4px;
}

.mc__badge {
  display: inline-block;
  margin-right: 6px;
  padding: 0 6px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.mc__instrs code {
  font-size: 13px;
}

.mc__sources {
  color: var(--hg-ink-2);
  font-size: 13px;
}

.mc__sources summary {
  cursor: pointer;
}

.mc__sources ul {
  margin: 6px 0 0;
  padding-left: 1.2em;
}

.mc__button {
  align-self: flex-start;
  min-height: 34px;
  padding: 0 14px;
  border: 0;
  border-radius: var(--hg-radius-control);
  background: var(--hg-ink);
  color: var(--hg-surface);
  font: inherit;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
}

.mc__button:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 2px;
}

.mc__foot {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}
</style>
