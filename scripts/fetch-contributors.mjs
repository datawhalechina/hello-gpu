#!/usr/bin/env node
/**
 * 从 GitHub 更新首页的贡献者：名单写进 docs/.vitepress/theme/contributors.json，头像存到 docs/public/images/contributors/。
 *
 * 网站每次部署前跑一次（.github/workflows/deploy.yml），所以新贡献者的提交合进 main 以后，不用改代码就会出现在首页。
 * 仓库里存的那一份是备用的：本地预览用它；部署时连不上 GitHub 也用它，所以读取失败只提醒，不让部署跟着失败。
 * 手动更新仓库里的那一份：npm run docs:contributors。
 *
 * 看的是 main 上的提交，按作者记到 GitHub 账号，提交多的排前面；合并操作、机器人、没有关联账号的提交不算。
 * 名字用 GitHub 主页上写的；想换个写法、加上身份，在 docs/.vitepress/theme/contributors.ts 里写。
 */
import { readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import process from 'node:process'
import { fileURLToPath } from 'node:url'

const API = 'https://api.github.com'
const REPO = 'datawhalechina/hello-gpu'
const PAGE = 100
/** 名字和头像几个人一批同时读，太多会被 GitHub 限流。 */
const BATCH = 8
const AVATAR = 320
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const LIST = path.join(ROOT, 'docs/.vitepress/theme/contributors.json')
const IMAGES = path.join(ROOT, 'docs/public/images/contributors')

/** 有哪些账号提交过：提交多的在前，一样多的按账号名排。 */
export function tally(commits) {
  const people = new Map()
  for (const { author, parents } of commits) {
    // 账号名会用在网址和文件名里，只收 GitHub 允许的字符。
    if (parents.length > 1 || author?.type !== 'User' || !/^[\w-]+$/.test(author.login)) continue
    const one = people.get(author.login) ?? { login: author.login, id: author.id, commits: 0 }
    one.commits += 1
    people.set(author.login, one)
  }
  return [...people.values()]
    .sort((a, b) => b.commits - a.commits || a.login.localeCompare(b.login, 'en'))
    .map(({ login, id }) => ({ login, id }))
}

/** 个人主页上的名字是别人随便填的：去掉看不见的字符，太长的截断。 */
const tidy = (name) => [...(name ?? '').replace(/\p{C}/gu, '').trim()].slice(0, 32).join('')

/**
 * 读出完整的名单。getJson、saveAvatar 由外面给，测试时不用联网。
 * 提交读不全就整个失败（免得名单少人）；某个人的名字或头像读不到，用上一次的顶着。
 */
export async function collect({ getJson, saveAvatar, before = [] }) {
  const commits = []
  for (let page = 1; ; page += 1) {
    const batch = await getJson(`${API}/repos/${REPO}/commits?sha=main&per_page=${PAGE}&page=${page}`)
    commits.push(...batch)
    if (batch.length < PAGE) break
  }
  const people = tally(commits)
  if (!people.length) throw new Error('没有读到任何提交')

  const profile = async ({ login, id }) => {
    const old = before.find((p) => p.login === login)
    const [name, avatar] = await Promise.all([
      getJson(`${API}/users/${login}`).then((user) => tidy(user.name) || login, () => old?.name ?? login),
      saveAvatar(login, id).catch(() => old?.avatar ?? null),
    ])
    return { login, name, avatar }
  }
  const list = []
  for (let i = 0; i < people.length; i += BATCH) list.push(...(await Promise.all(people.slice(i, i + BATCH).map(profile))))
  return list
}

async function get(url, headers) {
  for (let tries = 1; ; tries += 1) {
    try {
      const res = await fetch(url, { headers, signal: AbortSignal.timeout(15_000) })
      if (res.ok) return res
      throw Object.assign(new Error(`${new URL(url).pathname} 返回 ${res.status}`), { final: res.status < 500 })
    } catch (error) {
      if (error.final || tries === 4) throw error
      await new Promise((resolve) => setTimeout(resolve, 500 * 2 ** tries))
    }
  }
}

async function getJson(url) {
  const token = process.env.GITHUB_TOKEN
  const res = await get(url, { accept: 'application/vnd.github+json', ...(token && { authorization: `Bearer ${token}` }) })
  return res.json()
}

async function saveAvatar(login, id) {
  const { default: sharp } = await import('sharp')
  const res = await get(`https://avatars.githubusercontent.com/u/${id}?v=4&s=${AVATAR}`)
  const file = `${login.toLowerCase()}.webp`
  const image = sharp(Buffer.from(await res.arrayBuffer())).resize(AVATAR, AVATAR, { fit: 'cover', withoutEnlargement: true })
  await writeFile(path.join(IMAGES, file), await image.webp({ quality: 86 }).toBuffer())
  return `/images/contributors/${file}`
}

async function main() {
  const { people: before } = JSON.parse(await readFile(LIST, 'utf8'))
  try {
    const people = await collect({ getJson, saveAvatar, before })
    await writeFile(LIST, `${JSON.stringify({ people }, null, 2)}\n`)
    const added = people.filter((p) => !before.some((b) => b.login === p.login)).map((p) => p.login)
    console.log(`贡献者：${people.length} 位${added.length ? `，新增 ${added.join('、')}` : ''}`)
  } catch (error) {
    const text = `没有更新贡献者名单，继续用仓库里的那一份：${error.cause?.message ?? error.message}`
    console.warn(process.env.GITHUB_ACTIONS ? `::warning::${text}` : text)
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main()
