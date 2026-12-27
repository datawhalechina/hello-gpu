<script setup lang="ts">
/**
 * 2-7 探索三「自己加偏置」（关卡自己的 scenes，不用登记组件）：x 一行接一行排在显存里，第 i 个元素该加哪个偏置。
 * 一个 3 行 5 列的小 x（列数不是 2 的幂），旋钮选偏置下标的写法：对的 i % cols，和两种常见的错 i / cols（行号）、
 * i % rows；步进器选第几个元素。上面按显存里的顺序排一条，下面按行列摆成矩阵，偏置 b[0]…b[4] 在矩阵上头。
 * 每格写着它加的偏置；加错的格子红色虚线框、带 ✗（不只靠颜色）。数在 fusion.ts（biasCells）。
 */
import { computed, ref, useId } from 'vue'
import Knob from '@kit/Knob.vue'
import RichText from '@kit/RichText.vue'
import { BIAS_DEMO, BIAS_INDEXERS, biasCells, cellOf, elementsOf, type BiasIndexer } from '../fusion.ts'

const titleId = `${useId()}-title`
const { rows: ROWS, cols: COLS } = BIAS_DEMO
const COUNT = elementsOf(BIAS_DEMO)

const OPTIONS = BIAS_INDEXERS.map((ix) => ({ value: ix.key, label: `\`${ix.code}\`` }))
const CODE = Object.fromEntries(BIAS_INDEXERS.map((ix) => [ix.key, ix.code])) as Record<BiasIndexer, string>
// 默认是能跑但不对的 i / cols（03 第 1 节「能跑但不好」）：读者自己找出该用哪个。
const indexer = ref<BiasIndexer>('row')
const pick = ref(7)

const cells = computed(() => biasCells(BIAS_DEMO, indexer.value))
const wrong = computed(() => cells.value.filter((c) => !c.ok).length)
const used = computed(() => [...new Set(cells.value.map((c) => c.uses))].sort((a, b) => a - b))
const matrix = computed(() => Array.from({ length: ROWS }, (_, r) => cells.value.slice(r * COLS, (r + 1) * COLS)))
const BIASES = Array.from({ length: COLS }, (_, c) => c)

const picked = computed(() => {
  const i = pick.value
  const { row, col } = cellOf(i, BIAS_DEMO)
  const cell = cells.value[i]
  const where = `第 ${i} 个元素在第 ${row} 行、第 ${col} 列：$${i} = ${row} \\times ${COLS} + ${col}$。`
  const value = `\`${CODE[indexer.value]} = ${cell.uses}\``
  return cell.ok ? `${where}${value}，加 \`b[${cell.uses}]\`，加对了。` : `${where}${value}，加了 \`b[${cell.uses}]\`，该加 \`b[${col}]\`。`
})

const verdict = computed(() => {
  if (!wrong.value) {
    return { ok: true, text: `${COUNT} 个元素都加对了：第 $i$ 个元素在第 $i \\bmod \\text{cols}$ 列，一行的 ${COLS} 个元素正好用一遍 \`b[0]\` 到 \`b[${COLS - 1}]\`。` }
  }
  const usedText = used.value.map((k) => `\`b[${k}]\``).join('、')
  const cause = indexer.value === 'row'
    ? '`i / cols` 算的是行号，同一行的元素加的都是同一个偏置；偏置是按列的'
    : `\`i % rows\` 在 0 到 ${ROWS - 1} 之间转，只用到 ${usedText}，和第几列无关`
  return { ok: false, text: `现象：${COUNT} 个元素里 ${wrong.value} 个加错了。原因：${cause}。怎么改：写成 \`bias[i % cols]\`。` }
})

function cellLabel(i: number, uses: number, ok: boolean): string {
  return `第 ${i} 个元素加 b[${uses}]${ok ? '' : '，加错了'}`
}
</script>

<template>
  <section class="bi" :aria-labelledby="titleId">
    <header class="bi__head">
      <span class="bi__eyebrow" aria-hidden="true">LAB</span>
      <strong :id="titleId" class="bi__title">第 <RichText text="$i$" /> 个元素加哪个偏置</strong>
      <span class="bi__tag">示意图</span>
    </header>
    <p class="bi__rules">
      <RichText text="$x$" /> 有 {{ ROWS }} 行 {{ COLS }} 列，在显存里一行接一行排；kernel 只看得到一维的下标 <RichText text="$i$。" />偏置每列一个：b[0] 到 b[{{ COLS - 1 }}]，每一行都加同一组。
    </p>

    <div class="bi__knobs">
      <Knob label="偏置的下标" code="bias[…]" :options="OPTIONS" v-model="indexer" />
      <Knob label="看第几个元素" code="i" mode="step" :min="0" :max="COUNT - 1" v-model="pick" />
    </div>

    <div class="bi__strip-wrap">
      <p class="bi__caption">显存里的顺序</p>
      <ol class="bi__strip" aria-label="x 在显存里的顺序，每格写着它加的偏置">
        <li
          v-for="cell in cells"
          :key="cell.i"
          class="bi__cell"
          :class="[`is-b${cell.uses}`, { 'is-wrong': !cell.ok, 'is-picked': cell.i === pick, 'is-row-start': cell.col === 0 && cell.i > 0 }]"
          :aria-label="cellLabel(cell.i, cell.uses, cell.ok)"
        >
          <span class="bi__i">{{ cell.i }}</span>
          <span class="bi__b"><RichText text="$b$" />{{ cell.uses }}<template v-if="!cell.ok"> ✗</template></span>
        </li>
      </ol>
    </div>

    <div class="bi__matrix-wrap">
      <p class="bi__caption">按行列摆开</p>
      <table class="bi__matrix">
        <caption class="bi__sr"><RichText text="$x$" /> 按行列摆开，表头是每一列该加的偏置</caption>
        <thead>
          <tr>
            <th scope="col"><span class="bi__sr">行</span></th>
            <th v-for="c in BIASES" :key="c" scope="col" :class="`is-b${c}`">b[{{ c }}]</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(row, r) in matrix" :key="r">
            <th scope="row">第 {{ r }} 行</th>
            <td
              v-for="cell in row"
              :key="cell.i"
              class="bi__cell"
              :class="[`is-b${cell.uses}`, { 'is-wrong': !cell.ok, 'is-picked': cell.i === pick }]"
            >
              <span class="bi__i">{{ cell.i }}</span>
              <span class="bi__b"><RichText text="$b$" />{{ cell.uses }}<template v-if="!cell.ok"> ✗</template></span>
            </td>
          </tr>
        </tbody>
      </table>
    </div>

    <p class="bi__readout" aria-live="polite"><RichText :text="picked" /></p>
    <p class="bi__verdict" :class="verdict.ok ? 'is-ok' : 'is-wrong'" aria-live="polite"><RichText :text="verdict.text" /></p>
  </section>
</template>

<style scoped>
/* 卡片、眉标、「示意图」标签同本关和 2-6 的场景。 */
.bi {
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

.bi__head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 4px 10px;
}

.bi__eyebrow {
  color: var(--hg-sky-ink);
  font-family: var(--hg-font-mono);
  font-size: var(--hg-text-label);
  font-weight: 700;
  letter-spacing: var(--hg-tracking-eyebrow);
}

.bi__title {
  font-family: var(--hg-font-display);
  font-size: 17px;
}

.bi__tag {
  margin-left: auto;
  padding: 1px 8px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  color: var(--hg-ink-2);
  font-size: 12px;
}

.bi__rules {
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.bi__knobs {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 12px 24px;
  padding: 14px 16px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
}

.bi__caption {
  margin: 0 0 6px;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.bi__sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

/* ---------- 一格：上面是下标 i，下面是它加的偏置；颜色按偏置分，加错的红色虚线框 ---------- */

.bi__cell {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0;
  min-width: 0;
  margin: 0;
  padding: 3px 2px;
  border: 2px solid transparent;
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  line-height: 1.2;
}

.bi__i {
  color: var(--hg-ink-3);
  font-size: 11px;
}

.bi__b {
  font-size: 13px;
  font-weight: 700;
  white-space: nowrap;
}

.bi__cell.is-b0 { background: var(--hg-group-0-soft); }
.bi__cell.is-b1 { background: var(--hg-group-1-soft); }
.bi__cell.is-b2 { background: var(--hg-group-2-soft); }
.bi__cell.is-b3 { background: var(--hg-group-3-soft); }
.bi__cell.is-b4 { background: var(--hg-group-4-soft); }

.bi__cell.is-wrong {
  border: 2px dashed var(--hg-error);
}

.bi__cell.is-wrong .bi__b {
  color: var(--hg-error-ink);
}

.bi__cell.is-picked {
  outline: 3px solid var(--hg-ink);
  outline-offset: 1px;
}

/* ---------- 显存里的顺序：一行接一行，换行处留一道缝 ---------- */

.bi__strip {
  display: grid;
  grid-template-columns: repeat(15, minmax(0, 1fr));
  gap: 3px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.bi__strip .is-row-start {
  margin-left: 6px;
}

/* ---------- 按行列摆开 ---------- */

.bi__matrix {
  display: table;
  width: auto;
  margin: 0;
  border-collapse: separate;
  border-spacing: 4px;
}

.bi__matrix th,
.bi__matrix td {
  padding: 0;
  border: 0;
  background: none;
}

.bi__matrix thead th {
  padding: 2px 6px;
  border-radius: var(--hg-radius-tag);
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.bi__matrix thead th.is-b0 { background: var(--hg-group-0-soft); }
.bi__matrix thead th.is-b1 { background: var(--hg-group-1-soft); }
.bi__matrix thead th.is-b2 { background: var(--hg-group-2-soft); }
.bi__matrix thead th.is-b3 { background: var(--hg-group-3-soft); }
.bi__matrix thead th.is-b4 { background: var(--hg-group-4-soft); }

.bi__matrix tbody th {
  padding-right: 6px;
  color: var(--hg-ink-2);
  font-size: 13px;
  font-weight: 400;
  white-space: nowrap;
}

.bi__matrix td.bi__cell {
  display: table-cell;
  width: 52px;
  text-align: center;
  vertical-align: middle;
}

.bi__matrix td .bi__i,
.bi__matrix td .bi__b {
  display: block;
}

.bi__readout {
  min-height: 1.6em;
  margin: 0;
  font-size: 15px;
}

.bi__verdict {
  margin: 0;
  font-size: 15px;
  font-weight: 600;
}

.bi__verdict.is-wrong {
  color: var(--hg-error-ink);
}

@media (max-width: 640px) {
  .bi {
    padding: 16px;
  }

  .bi__strip {
    grid-template-columns: repeat(5, minmax(0, 1fr));
  }

  .bi__strip .is-row-start {
    margin-left: 0;
  }

  .bi__matrix td.bi__cell {
    width: 44px;
  }
}
</style>
