<script setup lang="ts">
/**
 * 新版首页（P-06；01、04、05）。
 *
 * 从上到下：首屏（3D 的「线程之海」铺满背景，标题和主按钮在中间）→ 三个区域（三座 3D 浮岛）→ 一关怎么走
 * （拿第一关的题真的玩一遍）→ GPU 图谱（往下滚，一张显卡从整卡拆到一个 WGP）→ 真卡上跑出来的数字（三条 3D 跑道）→
 * 关于这个项目（Datawhale、GitHub、旧版教程）→ 贡献者。
 * 首屏伸到透明的顶栏下面，所以页面的 frontmatter 要写 immersive: true（HgLayout）。整页跟着亮暗切换。
 *
 * 主按钮分新老访客，规则和世界地图、区域首页是同一套（docs/course/journey.ts）：
 * - 第一次来（isNewcomer）：「开始冒险」和「定级测试」。开始冒险去新手村第一关；第一关还没上线时去前言，
 *   前言里有三类读者各自的起点。
 * - 再来：whereAmI 找最近打开、还没完成的已上线关卡，按钮是「继续上次的关卡」；没有这样的关卡时是下一关
 *   （「开始下一关」），下一关还在建设中就去世界地图，全部走完去「我的成长」。没做过定级、关卡也没走完的读者，
 *   旁边一直有「定级测试」。
 * 存档读出来之前不知道是哪一种，按钮这一块先按第一次来的样子占住位置、不显示，免得先说错再改口（同世界地图的欢迎区）。
 *
 * 区域的名字、一句话、推荐等级、运行环境、适合谁、关卡数都从 outline.json 读；真卡的耗时从实验档案馆的条目读
 * （homeProof.data.ts）；旧版教程的入口是旧版目录页 /v1/（M-01）；贡献者的名单部署时从 GitHub 读（../contributors.ts）。
 */
import { computed, onBeforeUnmount, onMounted, ref, useId } from 'vue'
import { withBase } from 'vitepress'
import HeroSea from './home/HeroSea.vue'
import HomeAbout from './home/HomeAbout.vue'
import HomeAtlas from './home/HomeAtlas.vue'
import HomePeople from './home/HomePeople.vue'
import HomeProof from './home/HomeProof.vue'
import HomeRace from './home/HomeRace.vue'
import ZoneIsland from './home/ZoneIsland.vue'
import { atlasVendors } from '../atlas.ts'
import { data as proof } from '@course/homeProof.data.ts'
import { archiveHref } from '@course/labArchive.ts'
import { isPublished, stageById, stageHref, STAGES, ZONES } from '@course/outline.ts'
import { isNewcomer, whereAmI } from '@course/journey.ts'
import { useProgress } from '@course/useProgress.ts'

const { state, loaded } = useProgress()
const uid = useId()

// ── 主按钮：新老访客 ─────────────────────────────────────────────────────

interface Hero {
  /** 按钮上面的一句话；name 是关卡的编号和名字，加粗。 */
  before: string
  name: string
  after: string
  primary: { text: string; href: string }
  /** 那句话说的就是主按钮去哪（老访客），读屏把它念成主按钮的说明。 */
  describes: boolean
  placement: boolean
}

const first = STAGES.find((s) => s.zone === 'novice')
const NEWCOMER: Hero = {
  before: '会 PyTorch 或写过算子？',
  name: '',
  after: '先做定级测试，跳过已经会的关卡。',
  primary: { text: '开始冒险', href: withBase(first && isPublished(first) ? stageHref(first) : '/preface/') },
  describes: false,
  placement: true,
}

const hero = computed<Hero>(() => {
  if (!loaded.value || isNewcomer(state)) return NEWCOMER
  const w = whereAmI(state)
  // 全部走完就不用再定级了（同世界地图的欢迎区）。
  if (!w) {
    return { before: '三个区域的关卡都走完了。', name: '', after: '', primary: { text: '看看我的成长', href: withBase('/me/') }, describes: true, placement: false }
  }
  const placement = !state.placement
  const name = `${w.stage.code} ${w.stage.title}`
  if (!isPublished(w.stage)) {
    return { before: '下一关是 ', name, after: '，还在建设中。', primary: { text: '看世界地图', href: withBase('/world/') }, describes: true, placement }
  }
  const last = w.reason === 'last'
  return {
    before: last ? '你上次停在 ' : '下一关是 ',
    name,
    after: '。',
    primary: { text: last ? '继续上次的关卡' : '开始下一关', href: withBase(stageHref(w.stage)) },
    describes: true,
    placement,
  }
})

// ── 首屏的 3D 背景：画布垫在文字下面，鼠标和点击从这一节转过去 ─────────────────

const sea = ref<InstanceType<typeof HeroSea> | null>(null)
const heroBox = ref<HTMLElement | null>(null)
const intro = ref<HTMLElement | null>(null)
const legend = ref<HTMLElement | null>(null)
const live = computed(() => sea.value?.state === 'live')

function onMove(event: PointerEvent) {
  if (event.pointerType !== 'touch') sea.value?.point(event)
}
function onClick(event: MouseEvent) {
  if (!(event.target as Element).closest('a, button')) sea.value?.dispatch(event)
}
function onScroll() {
  const h = heroBox.value?.offsetHeight
  if (h) sea.value?.scroll(window.scrollY / h)
}
onMounted(() => window.addEventListener('scroll', onScroll, { passive: true }))
onBeforeUnmount(() => window.removeEventListener('scroll', onScroll))

// ── 三个区域：全部来自 outline.json ───────────────────────────────────────

const zones = ZONES.map((zone) => {
  const stages = STAGES.filter((s) => s.zone === zone.id)
  const bosses = stages.filter((s) => s.kind === 'boss').length
  return {
    ...zone,
    href: withBase(`/${zone.id}/`),
    count: bosses ? `${stages.length - bosses} 关 + Boss` : `${stages.length} 关`,
  }
})

const atlas = atlasVendors[0]

// ── 真卡上跑出来的数字：全部来自档案条目 ────────────────────────────────────

const proofStage = proof && stageById(proof.stage)
const proofLinks = proof && proofStage
  ? [
      { text: `${proofStage.code} ${proofStage.title}`, href: isPublished(proofStage) ? stageHref(proofStage) : '/world/' },
      { text: '看原始样本', href: archiveHref(proof.id) },
    ]
  : []
</script>

<template>
  <div class="hg-home">
    <section
      ref="heroBox"
      class="hg-home__hero"
      :class="{ 'is-live': live }"
      :aria-labelledby="`${uid}-title`"
      @pointermove="onMove"
      @pointerleave="sea?.point(null)"
      @click="onClick"
    >
      <HeroSea ref="sea" class="hg-home__sea" :text="intro" :foot="legend" />
      <div ref="intro" class="hg-home__intro">
        <h1 :id="`${uid}-title`" class="hg-home__title">闯关学 <span class="hg-home__keep">AMD GPU 编程</span></h1>
        <p class="hg-home__lead">先在浏览器里看懂 GPU 怎么执行，再到真卡上把算子推近硬件上限。</p>
        <div class="hg-home__start" :class="{ 'is-loading': !loaded }" :aria-busy="!loaded">
          <p class="hg-home__actions">
            <a
              class="hg-home__btn is-primary"
              :href="hero.primary.href"
              :aria-describedby="hero.describes ? `${uid}-line` : undefined"
            >{{ hero.primary.text }}</a>
            <a v-if="hero.placement" class="hg-home__btn" :href="withBase('/placement/')">定级测试</a>
          </p>
          <p :id="`${uid}-line`" class="hg-home__line" :class="{ 'is-phrases': !hero.name }">
            <span>{{ hero.before }}</span><strong v-if="hero.name">{{ hero.name }}</strong><span>{{ hero.after }}</span>
          </p>
        </div>
      </div>
      <p v-if="sea?.state !== 'off'" ref="legend" class="hg-home__legend">
        <!-- 画面还没下载完时先占住位置，免得按钮出来时把下面顶开。 -->
        <button v-if="live || !sea || sea.state === 'wait'" type="button" class="hg-home__wave" :class="{ 'is-waiting': !live }" @click="sea?.dispatch()">派一批活</button>
        <span class="is-phrases"><span>示意图：一个方块是一个线程，</span><span>32 个一组，一起往前走。</span></span>
      </p>
    </section>

    <section class="hg-home__part" :aria-labelledby="`${uid}-zones`">
      <header class="hg-home__head">
        <h2 :id="`${uid}-zones`" class="hg-home__h2">三个区域，由浅到深</h2>
        <p class="hg-home__sub">
          区域从不上锁，推荐等级只是建议。全部关卡在<a :href="withBase('/world/')">世界地图</a>上。
        </p>
      </header>
      <ul class="hg-home__zones">
        <li v-for="z in zones" :key="z.id" class="hg-home__zone" :data-zone="z.id" data-island-host>
          <ZoneIsland class="hg-home__island" :zone="z.id" />
          <h3 class="hg-home__zname">
            <a :href="z.href">{{ z.name }}</a>
            <span class="hg-home__lv">Lv.{{ z.lv[0] }}–{{ z.lv[1] }}</span>
          </h3>
          <p class="hg-home__zsummary">{{ z.summary }}</p>
          <dl class="hg-home__facts">
            <div><dt>适合</dt><dd>{{ z.readers }}</dd></div>
            <div><dt>环境</dt><dd>{{ z.env }}</dd></div>
            <div><dt>关卡</dt><dd>{{ z.count }}</dd></div>
          </dl>
        </li>
      </ul>
    </section>

    <section class="hg-home__part hg-home__how" :aria-labelledby="`${uid}-how`">
      <header class="hg-home__head">
        <h2 :id="`${uid}-how`" class="hg-home__h2">一关怎么走</h2>
        <p class="hg-home__sub">
          拿第一关的题试一下。要准备什么环境、从哪里开始，<a :href="withBase('/preface/')">前言</a>里都有。
        </p>
      </header>
      <HomeRace />
    </section>

    <section class="hg-home__part is-pinned" :aria-labelledby="`${uid}-atlas`">
      <HomeAtlas>
        <h2 :id="`${uid}-atlas`" class="hg-home__h2">GPU 图谱</h2>
        <p class="hg-home__sub is-phrases">
          <span>图谱里的 {{ atlas.products }} 款 AMD GPU 都能这样拆开。</span><span>这里拆的是 RX 9070 XT 的示意模型。</span>
        </p>
        <p class="hg-home__actions is-start">
          <a class="hg-home__btn" :href="withBase(`${atlas.href}?architecture=rdna4#explore`)" target="_self">打开图谱</a>
        </p>
      </HomeAtlas>
    </section>

    <section v-if="proof && proofStage" class="hg-home__part" :aria-labelledby="`${uid}-proof`">
      <HomeProof :proof="proof" :links="proofLinks">
        <h2 :id="`${uid}-proof`" class="hg-home__h2">真卡上跑出来的数字</h2>
        <p class="hg-home__sub">
          试炼场的 {{ proofStage.code }} 要你自己写一个 Attention，和 PyTorch 自带的比。同一块卡、同一份输入，参考解的速度是照公式直接算的
        </p>
      </HomeProof>
    </section>

    <section class="hg-home__part" :aria-labelledby="`${uid}-about`">
      <HomeAbout>
        <h2 :id="`${uid}-about`" class="hg-home__h2 is-small">关于这个项目</h2>
      </HomeAbout>
    </section>

    <section class="hg-home__part" :aria-labelledby="`${uid}-people`">
      <HomePeople :title="`${uid}-people`">
        <h2 :id="`${uid}-people`" class="hg-home__h2">贡献者</h2>
      </HomePeople>
    </section>
  </div>
</template>

<style scoped>
.hg-home {
  --home-pad: 24px;
  position: relative;
  overflow-x: clip;
  display: flex;
  flex-direction: column;
  gap: 136px;
  padding-bottom: 144px;
}

/* 首屏占满整个宽度，其余各节回到版心。 */
.hg-home__part {
  position: relative;
  width: 100%;
  max-width: var(--hg-shell-max);
  margin: 0 auto;
  padding: 0 var(--home-pad);
}

/*
 * 首屏以下的背景：一关怎么走、真卡数据、页尾各有一片从屏幕边上照进来的光，颜色和首屏天边的三团是一套。
 * 每团光都收在自己的框里，边上不会切出直线；中间多给两个停靠点，衰减得更柔。
 */
.hg-home__how::before,
.hg-home::after {
  content: '';
  position: absolute;
  z-index: -1;
  pointer-events: none;
}

.hg-home__how::before {
  inset: -14% calc(50% - 50vw);
  opacity: 0.62;
  background:
    radial-gradient(40% 48% at 80% 50%, var(--hg-scene-glow-3), color-mix(in srgb, var(--hg-scene-glow-3) 52%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-3) 14%, transparent) 70%, transparent),
    radial-gradient(30% 34% at 44% 66%, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent), color-mix(in srgb, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent) 52%, transparent) 38%, color-mix(in srgb, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent) 14%, transparent) 70%, transparent);
}


.hg-home::after {
  inset: auto 0 0;
  height: 520px;
  opacity: 0.8;
  background:
    radial-gradient(48% 84% at 6% 100%, var(--hg-scene-glow-1), color-mix(in srgb, var(--hg-scene-glow-1) 52%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-1) 14%, transparent) 70%, transparent),
    radial-gradient(42% 58% at 52% 100%, color-mix(in srgb, var(--hg-scene-glow-2) 62%, transparent), color-mix(in srgb, color-mix(in srgb, var(--hg-scene-glow-2) 62%, transparent) 52%, transparent) 38%, color-mix(in srgb, color-mix(in srgb, var(--hg-scene-glow-2) 62%, transparent) 14%, transparent) 70%, transparent),
    radial-gradient(48% 84% at 95% 100%, var(--hg-scene-glow-3), color-mix(in srgb, var(--hg-scene-glow-3) 52%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-3) 14%, transparent) 70%, transparent);
}

.hg-shell.is-plain .hg-home__how::before,
.hg-shell.is-plain .hg-home::after {
  content: none;
}

/* ---------- 首屏：文字在天上，方块在脚下；画布垫在下面，伸到透明的顶栏后面 ---------- */

.hg-home__hero {
  --top: 57px;
  position: relative;
  display: flex;
  flex-direction: column;
  align-items: center;
  min-height: clamp(640px, calc(100svh - var(--top)), 940px);
  text-align: center;
}

.hg-home__sea {
  position: absolute;
  z-index: -1;
  inset: calc(-1 * var(--top)) 0 0;
}

.hg-shell.is-plain .hg-home__sea,
.hg-shell.is-plain .hg-home__legend {
  display: none;
}

.hg-shell.is-plain .hg-home__hero {
  min-height: 0;
}

.hg-shell.is-plain .hg-home__intro {
  margin-bottom: 0;
}

/* 窄屏折行时在逗号、问号后面折，不拆开词。 */
.is-phrases > span {
  display: inline-block;
}

.hg-home__intro {
  display: flex;
  flex-direction: column;
  align-items: center;
  max-width: 1040px;
  padding: clamp(36px, 9svh, 92px) var(--home-pad) 0;
  /* 画面最少要这么高，小核才站得下；屏幕太矮时首屏比屏幕高一截。 */
  margin-bottom: 290px;
}

.hg-home__title {
  margin: 0;
  padding: 0;
  border: 0;
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: clamp(44px, 6.6vw, 88px);
  font-weight: 700;
  line-height: 1.12;
  letter-spacing: -0.03em;
}

.hg-home__keep {
  white-space: nowrap;
}

.hg-home__lead {
  max-width: 34em;
  margin: 18px 0 0;
  color: var(--hg-ink-2);
  font-size: clamp(17px, 1.5vw, 20px);
  line-height: 1.6;
  text-wrap: balance;
}

.hg-home__start {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 14px;
  margin-top: 28px;
}

/* 存档读出来之前不知道是新访客还是老访客，先占住位置（按第一次来的样子），不显示。 */
.hg-home__start.is-loading {
  visibility: hidden;
}

.hg-home__line {
  min-height: 1.6em;
  margin: 0;
  color: var(--hg-ink-2);
  font-size: 15px;
  text-wrap: balance;
}

.hg-home__line strong {
  color: var(--hg-ink);
}

.hg-home__actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 12px;
  margin: 0;
}

.hg-home__actions.is-start {
  justify-content: flex-start;
  margin-top: 20px;
}

/* 主按钮深墨底、反色字（暗色下反过来），次按钮是半透明的玻璃；强调色只留给进度和焦点（01 第 2.2 节）。 */
.hg-home__btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 52px;
  padding: 0 28px;
  border: var(--hg-border-width) solid color-mix(in srgb, var(--hg-ink) 16%, transparent);
  border-radius: var(--hg-radius-pill);
  background: color-mix(in srgb, var(--hg-surface) 62%, transparent);
  color: var(--hg-ink);
  font-size: 17px;
  font-weight: 600;
  line-height: 1.3;
  text-decoration: none;
  backdrop-filter: blur(14px);
  transition: transform var(--motion-fast) var(--motion-ease-out), box-shadow var(--motion-fast) var(--motion-ease-out),
    border-color var(--motion-fast) var(--motion-ease-out);
}

.hg-home__btn.is-primary {
  border-color: transparent;
  background: var(--hg-ink);
  color: var(--hg-bg);
  box-shadow: 0 14px 34px -12px color-mix(in srgb, var(--hg-ink) 46%, transparent);
}

.hg-home__btn:hover {
  border-color: color-mix(in srgb, var(--hg-ink) 36%, transparent);
  text-decoration: none;
  transform: translateY(-2px);
}

.hg-home__btn.is-primary:hover {
  box-shadow: 0 20px 40px -12px color-mix(in srgb, var(--hg-ink) 54%, transparent);
}

.hg-home__btn:active {
  transform: none;
}

.hg-home__btn:focus-visible,
.hg-home__wave:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 3px;
}

.hg-home__legend {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: center;
  gap: 8px 14px;
  margin: auto 0 0;
  padding: 0 var(--home-pad) 10px;
  color: var(--hg-ink-2);
  font-size: 14px;
  text-wrap: balance;
}

.hg-home__wave {
  min-height: 36px;
  padding: 0 16px;
  border: var(--hg-border-width) solid var(--hg-border-strong);
  border-radius: var(--hg-radius-pill);
  background: color-mix(in srgb, var(--hg-surface) 80%, transparent);
  color: var(--hg-ink);
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  backdrop-filter: blur(10px);
}

.hg-home__wave.is-waiting {
  visibility: hidden;
}

.hg-home__wave:hover {
  border-color: var(--hg-ink-2);
}

/* ---------- 小节标题 ---------- */

.hg-home__head {
  margin-bottom: 44px;
}

.hg-home__h2 {
  margin: 0;
  padding: 0;
  border: 0;
  font-size: clamp(30px, 3.6vw, 46px);
  line-height: 1.18;
  letter-spacing: -0.02em;
}

/* 下面的正文自己就是大字，标题只当一行小字。 */
.hg-home__h2.is-small {
  color: var(--hg-ink-2);
  font-size: 17px;
  font-weight: 600;
  letter-spacing: 0;
}

.hg-home__sub {
  max-width: 38em;
  margin: 12px 0 0;
  color: var(--hg-ink-2);
  font-size: 17px;
  text-wrap: pretty;
}

/* ---------- 三个区域：岛直接浮在页面上，不加卡片框；整列都能点（名字链接的伪元素铺满），读屏只念名字 ---------- */

.hg-home__zones {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 40px 36px;
  margin: 0;
  padding: 0;
  list-style: none;
}

.hg-home__zone {
  position: relative;
  margin: 0;
  color: var(--hg-ink);
}

/* 每座岛后面一团自己颜色的光。 */
.hg-home__zone::before {
  content: '';
  position: absolute;
  z-index: -1;
  top: -6%;
  right: -14%;
  left: -14%;
  aspect-ratio: 1 / 0.94;
  background: radial-gradient(closest-side, color-mix(in srgb, var(--hg-accent-2) 22%, transparent), color-mix(in srgb, var(--hg-accent-2) 11%, transparent) 42%, color-mix(in srgb, var(--hg-accent-2) 3%, transparent) 74%, transparent);
  transition: opacity var(--motion-slow) var(--motion-ease-out);
  opacity: 0.62;
}

.hg-home__zone:hover::before {
  opacity: 1;
}

.hg-home__island {
  aspect-ratio: 1 / 1.02;
  margin: 0 -4% 6px;
}

.hg-shell.is-plain .hg-home__island,
.hg-shell.is-plain .hg-home__zone::before {
  display: none;
}

.hg-home__zname {
  display: flex;
  align-items: baseline;
  gap: 12px;
  margin: 0;
  font-size: 28px;
  letter-spacing: -0.01em;
}

.hg-home__zname a {
  color: var(--hg-ink);
  text-decoration: none;
}

.hg-home__zname a::after {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: 28px;
}

.hg-home__zname a:focus-visible {
  outline: none;
}

.hg-home__zname a:focus-visible::after {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 6px;
}

.hg-home__lv {
  color: var(--hg-accent-ink);
  font-size: 17px;
  font-weight: 600;
  letter-spacing: 0;
  white-space: nowrap;
}

[data-zone='trial'] .hg-home__lv {
  color: color-mix(in srgb, var(--hg-accent-2) 84%, var(--hg-ink));
}

.hg-home__zsummary {
  min-height: 3.4em;
  margin: 8px 0 16px;
  font-size: 17px;
  line-height: 1.7;
  text-wrap: pretty;
}

.hg-home__facts {
  display: grid;
  gap: 6px;
  margin: 0;
  font-size: 14px;
}

.hg-home__facts div {
  display: grid;
  grid-template-columns: 3em minmax(0, 1fr);
}

.hg-home__facts dt {
  color: var(--hg-ink-2);
  font-weight: 400;
}

.hg-home__facts dd {
  margin: 0;
  color: var(--hg-ink);
}

/* ---------- 滚到哪一节，哪一节浮上来；图谱自己跟着滚动走，不再加一层。不支持滚动动画的浏览器直接显示 ---------- */

@supports (animation-timeline: view()) {
  @media (prefers-reduced-motion: no-preference) {
    .hg-shell:not([data-hg-motion='reduce']) .hg-home__part:not(.is-pinned) {
      animation: hg-home-rise linear both;
      animation-timeline: view();
      animation-range: entry 0% entry 42%;
    }
  }
}

@keyframes hg-home-rise {
  from {
    opacity: 0.001;
    translate: 0 56px;
  }
}

/* ---------- 平板和手机 ---------- */

@media (max-width: 899px) {
  .hg-home {
    gap: 96px;
    padding-bottom: 80px;
  }

  /* 窄屏上这两节又高又窄，光按屏幕宽度定大小，不拉成竖条。 */
  .hg-home__how::before {
    background:
      radial-gradient(74vw 74vw at 96% 34%, var(--hg-scene-glow-3), color-mix(in srgb, var(--hg-scene-glow-3) 52%, transparent) 38%, color-mix(in srgb, var(--hg-scene-glow-3) 14%, transparent) 70%, transparent),
      radial-gradient(70vw 60vw at 10% 70%, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent), color-mix(in srgb, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent) 52%, transparent) 38%, color-mix(in srgb, color-mix(in srgb, var(--hg-scene-sweep) 26%, transparent) 14%, transparent) 70%, transparent);
  }
}

@media (max-width: 767px) {
  .hg-home {
    --home-pad: 18px;
    gap: 80px;
  }

  .hg-home__head {
    margin-bottom: 26px;
  }

  .hg-home__intro {
    padding-top: 34px;
  }

  /* 岛竖着排：岛在上、字在下，岛收小一点。 */
  .hg-home__zones {
    grid-template-columns: minmax(0, 1fr);
    gap: 52px;
  }

  .hg-home__island {
    max-width: 330px;
    margin: 0 auto 6px;
  }

  .hg-home__zsummary {
    min-height: 0;
  }
}
</style>
