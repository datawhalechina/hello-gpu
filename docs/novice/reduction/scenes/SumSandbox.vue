<script setup lang="ts">
/**
 * 1-10 的挑战「两组一起求和」（关卡自己的 scenes，不用登记组件）。
 *
 * sum_all：派 2 组、每组 64 个线程，把 a 里 128 个数加进 out[0]。读者补三个空：循环搭到哪为止、每一轮之后等不等、
 * 最后那一行谁把什么加进 out[0]。judge 判三颗星；variants 用同一份代码换成 4 组、每组 32 个线程再跑一次（★3）。
 * 结果插槽：
 * - 点「单步」时，TreeBoard 展开四层单步显微镜（阶段快跳、寄存器 s/while/if、64 线程双小队 + 同步闸门、动态流光配对弧线与本拍算式、双车间并行单步）；
 * - 点「运行」后，还可切换查看主配置（2 组 × 64 线程）或 ★3 验证配置（4 组 × 32 线程）的货架与泳道细节。
 */
import { computed, onMounted, ref } from 'vue'
import Sandbox from '@kit/Sandbox.vue'
import { lazy } from '@kit/lazy.ts'
import RichText from '@kit/RichText.vue'
import { useChallenge } from '@course/useChallenge.ts'
import { useProgress } from '@course/useProgress.ts'
import {
  HINTS, STAGE_ID, SUM_ARGS, SUM_BLANKS, SUM_CODE, SUM_LAUNCH, SUM_N, SUM_TOTAL, SUM_VARIANTS, VARIANT_LAUNCH, judge, launchLine,
  runSummary, sumRaces, unputReads,
} from '../challenge.ts'

// 货架板（连同逐拍细看、同步泳道）有几千行，单独打包，不放进首屏要等的 JS（09 第 6 节）：
// 页面先显示服务端渲染好的货架板，脚本在后台下载，滚到它附近才接管点击。
const TreeBoard = lazy(() => import('./TreeBoard.vue'))

const progress = useProgress()
const challenge = useChallenge({ stage: STAGE_ID, id: 'sum', hints: HINTS })

/** 挂载之前（服务端渲染、水合）按 HIP 写，和沙盒一样；挂载以后跟着写法偏好。 */
const mounted = ref(false)
const pickedRun = ref(0)
const lang = computed(() => (mounted.value ? progress.state.prefs.lang : 'hip'))
const line = computed(() => launchLine('sum_all', SUM_LAUNCH, lang.value))

function runHasIssue(r: { result: Parameters<typeof sumRaces>[0]; launch: { grid: number; block: number } }): boolean {
  if (!r.result.ok) return true
  const out = r.result.arrays.out?.[0] ?? 0
  if (out !== SUM_TOTAL) return true
  if (sumRaces(r.result).total > 0) return true
  if (unputReads(r.result).length > 0) return true
  return false
}

onMounted(() => {
  mounted.value = true
})
</script>

<template>
  <Sandbox
    :title="`两组一起求和：${SUM_LAUNCH.grid} 组，每组 ${SUM_LAUNCH.block} 个线程`"
    :code="SUM_CODE"
    :blanks="SUM_BLANKS"
    :launch="SUM_LAUNCH"
    :args="SUM_ARGS"
    :variants="SUM_VARIANTS"
    :judge="judge"
    :challenge="challenge"
    file="sum_all"
    @result="pickedRun = 0"
  >
    <template #controls>
      <div class="ss">
        <p class="ss__launch">
          <span class="ss__launch-label">启动时这样写：</span>
          <code translate="no">{{ line }}</code>
        </p>
        <p class="ss__note"><code>a</code> 里 {{ SUM_N }} 个数，<code>a[j] = j + 1</code>，加起来是 {{ SUM_TOTAL }}；<code>out</code> 只有 1 格，一开始是 0。派 {{ SUM_LAUNCH.grid }} 组，每组 {{ SUM_LAUNCH.block }} 个线程。点「运行」以后，同一份代码还会换成 {{ VARIANT_LAUNCH.grid }} 组、每组 {{ VARIANT_LAUNCH.block }} 个线程，再跑一次（第三颗星看它）。</p>
      </div>
    </template>
    <template #result="{ result, step, runs, source, jumpStep, stepList }">
      <div class="ss__result">
        <div v-if="runs.length && !step" class="ss__runs-bar">
          <ul class="ss__runs">
            <li v-for="(run, k) in runs" :key="k"><RichText :text="runSummary(run)" /><span v-if="k > 0" class="ss__runs-tag">（第三颗星看这一次）</span></li>
          </ul>
          <div v-if="runs.length > 1" class="ss__run-tabs" role="group" aria-label="切换查看哪一次运行">
            <button
              v-for="(run, k) in runs"
              :key="k"
              type="button"
              class="ss__run-tab"
              :class="{ 'is-bad': runHasIssue(run) }"
              :aria-pressed="pickedRun === k"
              @click="pickedRun = k"
            >
              <span>{{ k === 0 ? `主配置：${run.launch.grid}组 × ${run.launch.block}线程` : `★3 验证：${run.launch.grid}组 × ${run.launch.block}线程` }}</span>
              <span v-if="runHasIssue(run)" class="ss__run-flag">!</span>
            </button>
          </div>
        </div>

        <TreeBoard
          :result="step ? result : (runs[pickedRun]?.result ?? result)"
          :launch="step ? (runs[0]?.launch ?? SUM_LAUNCH) : (runs[pickedRun]?.launch ?? runs[0]?.launch ?? SUM_LAUNCH)"
          :args="SUM_ARGS"
          :expected="SUM_TOTAL"
          :source="source"
          :step="step"
          :step-list="step ? stepList : null"
          :jump-step="step ? jumpStep : null"
          empty-text="还没运行：把虚线框里的三个空补好，点「运行」看结果，或点「单步」逐拍看每条指令怎样筛线程、过同步闸门、在货架上两两相加。"
        />
      </div>
    </template>
  </Sandbox>
</template>

<style scoped>
/* 沙盒的旋钮区是横排换行的（.hg-sandbox__controls），这一块占满一行：启动代码、说明上下排（同 1-9 的沙盒）。 */
.ss {
  display: flex;
  flex: 1 1 100%;
  flex-direction: column;
  gap: 6px;
  min-width: 0;
}

.ss__launch {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 2px 6px;
  margin: 0;
  font-size: 14px;
}

.ss__launch-label {
  color: var(--hg-ink-2);
}

.ss__launch code {
  overflow-wrap: anywhere;
  font-family: var(--hg-font-mono);
  font-size: 13px;
}

.ss__note {
  margin: 0;
  color: var(--hg-ink-3);
  font-size: 13px;
}

.ss__result {
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}

.ss__runs-bar {
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 8px 12px;
}

.ss__runs {
  display: flex;
  flex-direction: column;
  gap: 4px;
  margin: 0;
  padding: 0;
  color: var(--hg-ink);
  font-size: 14px;
  font-weight: 600;
  list-style: none;
}

.ss__runs li {
  margin: 0;
}

.ss__runs-tag {
  color: var(--hg-ink-3);
  font-weight: 500;
}

.ss__run-tabs {
  display: inline-flex;
  flex-wrap: wrap;
  padding: 3px;
  border: var(--hg-border-width) solid var(--hg-border);
  border-radius: var(--hg-radius-control);
  background: var(--hg-surface-2);
  gap: 3px;
}

.ss__run-tab {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  min-height: 28px;
  padding: 0 10px;
  border: var(--hg-border-width) solid transparent;
  border-radius: var(--hg-radius-tag);
  background: transparent;
  color: var(--hg-ink-2);
  font-family: var(--hg-font-mono);
  font-size: 11.5px;
  font-weight: 600;
  cursor: pointer;
}

.ss__run-tab[aria-pressed='true'] {
  border-color: var(--hg-border-strong);
  background: var(--hg-surface);
  color: var(--hg-ink);
}

.ss__run-flag {
  display: inline-grid;
  place-items: center;
  width: 14px;
  height: 14px;
  border-radius: var(--hg-radius-pill);
  background: var(--hg-error);
  color: #fff;
  font-size: 9px;
  font-weight: 700;
}
</style>
