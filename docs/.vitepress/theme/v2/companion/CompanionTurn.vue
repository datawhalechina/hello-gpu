<script setup lang="ts">
/** 聊天里的一轮：读者说的靠右；小核说的直接排文字，做过的事一行一行列出来，点了能回去看，题目和报错是卡片。 */
import { withBase } from 'vitepress'
import CompanionQuiz from './CompanionQuiz.vue'
import CompanionText from './CompanionText.ts'
import CpIcon from './CpIcon.vue'
import ProblemCard from './ProblemCard.vue'
import RichText from '@kit/RichText.vue'
import { goTo } from './guide.ts'
import { answer, home, look, pageReader, toSetup, type Turn, type TurnBlock } from './store.ts'

defineProps<{ turn: Turn; last: boolean }>()

/** 旧对话里的一行，页面重新打开过，靠记号再找到那个地方。 */
function revisit(block: Extract<TurnBlock, { kind: 'step' }>) {
  const el = block.el?.isConnected ? block.el : pageReader().locate(block.mark)
  if (!el) return
  if (innerWidth < 768) look.value = 'mini'
  void goTo(el, '', home.avatar?.getBoundingClientRect() ?? null)
}
</script>

<template>
  <div v-if="turn.role === 'user'" class="hg-cp__me">
    <blockquote v-if="turn.quote" class="hg-cp__quote"><RichText :text="turn.quote.text" /></blockquote>
    <p>{{ turn.text }}</p>
  </div>

  <div v-else class="hg-cp__it">
    <template v-for="(block, i) in turn.blocks" :key="i">
      <div v-if="block.kind === 'text'" class="hg-cp__say"><CompanionText :text="block.text" :live="turn.live && i === turn.blocks.length - 1" /></div>

      <component
        :is="block.mark ? 'button' : 'p'"
        v-else-if="block.kind === 'step'"
        :type="block.mark ? 'button' : undefined"
        class="hg-cp__step"
        :class="{ 'is-running': !block.done && turn.live }"
        :title="block.mark ? '再去看一眼' : undefined"
        @click="revisit(block)"
      >
        <CpIcon :name="block.icon" :size="15" />
        <span><RichText :text="block.text" /></span>
      </component>

      <CompanionQuiz v-else-if="block.kind === 'quiz'" :block="block" />

      <ProblemCard v-else :problem="block.problem">
        <template v-if="last" #default>
          <button type="button" class="hg-cp__chip" @click="answer()">再试一次</button>
          <a v-if="block.problem.where === 'settings'" class="hg-cp__chip" :href="withBase('/me/#companion')" @click="toSetup(true)">去设置</a>
        </template>
      </ProblemCard>
    </template>
  </div>
</template>
