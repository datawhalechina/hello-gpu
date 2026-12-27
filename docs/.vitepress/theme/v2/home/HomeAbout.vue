<script setup lang="ts">
/**
 * 首页「关于这个项目」：一整段大字，两个去处就写在句子里。标题由首页从插槽放进来。
 *
 * 往下滚时一个词一个词亮起来，全在样式里（滚动驱动的动画）；不支持的浏览器、减弱动效和简洁模式直接显示完整的字。
 */
import { withBase } from 'vitepress'

const REPO = 'https://github.com/datawhalechina/hello-gpu'
const ORG = 'https://github.com/datawhalechina'

interface Word { text: string; href?: string; icon?: 'whale' | 'github' }
/** 两句话，宽屏上各占一行。 */
const SAY: Word[][] = [
  [
    { text: 'Hello GPU ' },
    { text: '由 ' },
    { text: 'Datawhale', href: ORG, icon: 'whale' },
    { text: ' 社区' },
    { text: '发起，' },
    { text: '在 ' },
    { text: 'GitHub', href: REPO, icon: 'github' },
    { text: ' 上开源。' },
  ],
  [
    { text: '纠错、' },
    { text: '复跑实验、' },
    { text: '补充实测数据，' },
    { text: '都欢迎' },
    { text: '提 issue ' },
    { text: '或 PR。' },
  ],
]
</script>

<template>
  <div class="hg-about">
    <slot />
    <p class="hg-about__say">
      <span v-for="(line, l) in SAY" :key="l" class="hg-about__line">
        <template v-for="(w, i) in line" :key="i">
          <a v-if="w.href" class="hg-about__word" :style="{ '--i': l * SAY[0].length + i }" :href="w.href" target="_blank" rel="noreferrer">
            <img v-if="w.icon === 'whale'" :src="withBase('/datawhale-logo.png')" alt="" width="400" height="400" loading="lazy" decoding="async" />
            <svg v-else viewBox="0 0 24 24" aria-hidden="true">
              <path d="M12 .3a12 12 0 0 0-3.8 23.4c.6.1.8-.3.8-.6v-2c-3.3.7-4-1.6-4-1.6-.6-1.4-1.4-1.8-1.4-1.8-1-.7.1-.7.1-.7 1.2 0 1.9 1.2 1.9 1.2 1 1.8 2.8 1.3 3.5 1 0-.8.4-1.3.7-1.6-2.7-.3-5.5-1.3-5.5-6 0-1.2.5-2.3 1.3-3.1-.2-.4-.6-1.6 0-3.2 0 0 1-.3 3.4 1.2a11.5 11.5 0 0 1 6 0c2.3-1.5 3.3-1.2 3.3-1.2.6 1.6.2 2.8 0 3.2.9.8 1.3 1.9 1.3 3.2 0 4.6-2.8 5.6-5.5 5.9.5.4.9 1 .9 2.2v3.3c0 .3.1.7.8.6A12 12 0 0 0 12 .3" />
            </svg>
            <span>{{ w.text }}</span>
          </a>
          <span v-else class="hg-about__word" :style="{ '--i': l * SAY[0].length + i }">{{ w.text }}</span>
        </template>
      </span>
    </p>
    <p class="hg-about__old">
      改版以前的内容都还在：<a :href="withBase('/v1/')">旧版教程</a>
    </p>
  </div>
</template>

<style scoped>
.hg-about__say {
  margin: 16px 0 0;
  color: var(--hg-ink);
  font-family: var(--hg-font-display);
  font-size: clamp(24px, 3.3vw, 36px);
  font-weight: 600;
  line-height: 1.6;
  letter-spacing: -0.01em;
}

.hg-about__line {
  display: block;
  text-wrap: balance;
  /* 只在标点和空格处折行，不拆开词。 */
  word-break: keep-all;
}

.hg-about__word {
  color: var(--hg-ink);
}

a.hg-about__word {
  border-radius: 6px;
  text-decoration: none;
  white-space: nowrap;
}

a.hg-about__word img,
a.hg-about__word svg {
  display: inline-block;
  width: 1.02em;
  height: 1.02em;
  margin-right: 0.2em;
  vertical-align: -0.15em;
}

a.hg-about__word svg {
  width: 0.9em;
  height: 0.9em;
  fill: currentColor;
  vertical-align: -0.09em;
}

a.hg-about__word span {
  text-decoration: underline;
  text-decoration-color: color-mix(in srgb, var(--hg-ink) 28%, transparent);
  text-decoration-thickness: 2px;
  text-underline-offset: 0.2em;
  transition: text-decoration-color var(--motion-fast) var(--motion-ease-out);
}

a.hg-about__word:hover span {
  text-decoration-color: currentColor;
}

.hg-about a:focus-visible {
  outline: 2px solid var(--hg-accent-ink);
  outline-offset: 4px;
}

.hg-about__old {
  margin: 30px 0 0;
  color: var(--hg-ink-2);
  font-size: 15px;
}

.hg-about__old a {
  border-radius: 4px;
  color: var(--hg-ink);
  font-weight: 600;
  text-decoration: underline;
  text-decoration-color: color-mix(in srgb, var(--hg-ink) 32%, transparent);
  text-underline-offset: 4px;
}

@supports (animation-timeline: view()) {
  @media (prefers-reduced-motion: no-preference) {
    .hg-shell:not([data-hg-motion='reduce']) .hg-about__say {
      view-timeline: --hg-about block;
    }

    /* 一个词接一个词；屏幕很高、页面已经到底时也要能全亮，所以在屏幕下半截就走完。 */
    .hg-shell:not([data-hg-motion='reduce']) .hg-about__word {
      animation: hg-about-light linear both;
      animation-timeline: --hg-about;
      animation-range: cover calc(12% + var(--i) * 1.5%) cover calc(18% + var(--i) * 1.5%);
    }
  }
}

/* 亮起来的那一下带一点强调色，和跑道上的光一样，过去以后落回正文的颜色。 */
@keyframes hg-about-light {
  from {
    color: var(--hg-ink);
    opacity: 0.16;
  }

  60% {
    color: var(--hg-accent-ink);
    opacity: 1;
  }

  to {
    color: var(--hg-ink);
  }
}
</style>
