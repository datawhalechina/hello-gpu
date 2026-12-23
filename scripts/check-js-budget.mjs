#!/usr/bin/env node
// 首屏 JS 预算检查（09 第 6 节：首屏 JavaScript 压缩后不超过 200 KB）。npm run docs:build 构建完以后调用，超出就失败。
// 用法：node scripts/check-js-budget.mjs [构建输出目录]（默认 docs/.vitepress/dist）
//
// 新版页面：docs/ 下 frontmatter 的 layout 是 hg、stage、dungeon 的页面（首页、区域页、关卡页、副本页、地图、手册……），
// docs/preview/ 下的内部预览页（看板、组件预览）不算。
// 首屏 JS：构建出来的页面 HTML 里 <script src>、<link href> 引用的 .js 文件（入口、主题块、页面块和页面块直接 import 的块），
// 逐个 gzip（默认压缩级别）后相加，1 KB 按 1024 字节算，超过预算就失败。import() 按需加载的块（defineAsyncComponent、
// docs/components/kit/lazy.ts）不在 HTML 里，不算。
// 另外列出「连同间接 import」：再加上这些块静态 import、HTML 里却没写的块。VitePress 只把页面块直接 import 的块写进 HTML
// （Rolldown 还不会把间接 import 提到页面块里），浏览器照样要在页面接管之前把它们下载完；这一列只列出来，不参与判断。
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { gzipSync } from 'node:zlib'
import { parseFrontmatter } from './course/frontmatter.mjs'

const BUDGET_KB = 200
/** 新版布局（docs/.vitepress/theme/index.ts 里的 v2Layouts）。 */
const V2_LAYOUTS = new Set(['hg', 'stage', 'dungeon'])
/** docs/ 下不是页面的目录。 */
const SKIP_DIRS = new Set(['.vitepress', 'public', 'node_modules'])
/** 内部预览页（看板、组件预览）的目录 docs/preview/：不算新版页面。 */
const INTERNAL_DIR = 'preview'
/** 构建出来的 JS 里的静态 import / export … from（相对路径）；import() 是按需加载，不匹配。 */
const STATIC_IMPORT = /\b(?:import|export)\s*(?:[\w$*{}\s,]+?from\s*)?["'](\.{1,2}\/[^"']+?\.js)["']/g

if (process.argv.length > 3) {
  console.error('用法：node scripts/check-js-budget.mjs [构建输出目录]')
  process.exit(1)
}

const repoRoot = fileURLToPath(new URL('../', import.meta.url))
const docsDir = resolve(repoRoot, 'docs')
const outputDir = process.argv[2] ? resolve(process.argv[2]) : resolve(docsDir, '.vitepress/dist')

/** docs/ 下所有新版页面的 Markdown，路径相对 docs/。 */
function listV2Pages(dir = '') {
  const pages = []
  for (const entry of readdirSync(join(docsDir, dir), { withFileTypes: true })) {
    const rel = dir ? `${dir}/${entry.name}` : entry.name
    if (entry.isDirectory()) {
      if (!SKIP_DIRS.has(entry.name) && rel !== INTERNAL_DIR) pages.push(...listV2Pages(rel))
    } else if (entry.name.endsWith('.md')) {
      const { data } = parseFrontmatter(readFileSync(join(docsDir, rel), 'utf8'))
      if (V2_LAYOUTS.has(data.layout)) pages.push(rel)
    }
  }
  return pages
}

/** 页面 HTML 里 <script src> 和 <link href> 引用的 .js 地址。 */
function scriptRefs(html) {
  const refs = new Set()
  for (const [tag] of html.matchAll(/<(?:script|link)\b[^>]*>/gi)) {
    const url = /\s(?:src|href)="([^"]+)"/i.exec(tag)?.[1]?.replace(/[?#].*$/, '')
    if (url?.endsWith('.js')) refs.add(url)
  }
  return refs
}

/**
 * 地址对应的构建文件：地址是「站点 base + 文件路径」，base 随部署目标变（/hello-gpu/ 或 /），
 * 所以从前往后去掉路径段，直到在输出目录里找到文件。找不到（包括外站地址）返回 null。
 */
function resolveRef(url) {
  if (/^(?:[a-z]+:)?\/\//i.test(url)) return null
  const parts = url.replace(/^\//, '').split('/')
  for (let i = 0; i < parts.length; i++) {
    const file = join(outputDir, ...parts.slice(i))
    if (existsSync(file)) return file
  }
  return null
}

const importsOf = new Map()
/** 一个 JS 文件静态 import 的块（输出目录里的文件路径）。 */
function staticImports(file) {
  let list = importsOf.get(file)
  if (!list) {
    list = []
    for (const [, spec] of readFileSync(file, 'utf8').matchAll(STATIC_IMPORT)) {
      const target = resolve(dirname(file), spec)
      if (existsSync(target)) list.push(target)
    }
    importsOf.set(file, list)
  }
  return list
}

const gzipSizes = new Map()
function gzipSize(file) {
  let size = gzipSizes.get(file)
  if (size === undefined) {
    size = gzipSync(readFileSync(file)).length
    gzipSizes.set(file, size)
  }
  return size
}

const kb = (bytes) => (bytes / 1024).toFixed(1)
const failures = []
const rows = []

for (const page of listV2Pages()) {
  const htmlPath = join(outputDir, page.replace(/\.md$/, '.html'))
  let html
  try {
    html = readFileSync(htmlPath, 'utf8')
  } catch (error) {
    failures.push(`docs/${page}：读不到构建出来的 ${htmlPath}（${error.code ?? error.message}）`)
    continue
  }
  const pending = []
  for (const url of scriptRefs(html)) {
    const file = resolveRef(url)
    if (file) pending.push(file)
    else failures.push(`docs/${page}：引用的 ${url} 在构建输出里找不到，没法计入首屏 JS`)
  }
  const files = new Set(pending)
  const all = new Set()
  while (pending.length) {
    const file = pending.pop()
    if (all.has(file)) continue
    all.add(file)
    pending.push(...staticImports(file))
  }
  const sum = (set) => [...set].reduce((total, file) => total + gzipSize(file), 0)
  rows.push({
    page: page.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '') || '（首页）',
    total: sum(files),
    withImports: sum(all),
    files: [...files],
  })
}

rows.sort((a, b) => b.total - a.total)
const limit = BUDGET_KB * 1024
for (const row of rows.filter((r) => r.total > limit)) {
  const biggest = row.files.sort((a, b) => gzipSize(b) - gzipSize(a)).slice(0, 3)
  const names = biggest.map((file) => `${file.slice(file.lastIndexOf('/') + 1)} ${kb(gzipSize(file))} KB`)
  failures.push(`${row.page}：首屏 JS ${kb(row.total)} KB，超出 ${kb(row.total - limit)} KB；最大的块 ${names.join('、')}`)
}

console.log(`首屏 JS（gzip 后，预算 ${BUDGET_KB} KB），${rows.length} 个新版页面，从大到小：`)
console.log('  HTML 引用  连同间接 import  页面')
for (const row of rows) {
  console.log(`  ${kb(row.total).padStart(6)} KB  ${kb(row.withImports).padStart(10)} KB  ${row.page}`)
}

if (failures.length) {
  console.error(`首屏 JS 预算检查没通过：${failures.length} 个问题。`)
  for (const failure of failures) console.error(`- ${failure}`)
  console.error('只有部分页面用、或者不在首屏的组件，改成按需加载：见 docs/components/kit/lazy.ts 的说明。')
  process.exitCode = 1
} else if (rows.length) {
  console.log(`首屏 JS 预算检查通过：最大的是 ${rows[0].page}，${kb(rows[0].total)} KB，离预算还有 ${kb(limit - rows[0].total)} KB。`)
} else {
  console.error(`首屏 JS 预算检查没通过：docs/ 下没有找到新版页面（layout: ${[...V2_LAYOUTS].join(' / ')}）。`)
  process.exitCode = 1
}
