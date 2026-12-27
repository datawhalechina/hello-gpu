import assert from 'node:assert/strict'
import { existsSync, readFileSync } from 'node:fs'
import test from 'node:test'
import { contributors, NOTES, toContributors } from '../../docs/.vitepress/theme/contributors.ts'
import { collect, tally } from '../fetch-contributors.mjs'

/** 首页的贡献者名单：部署前从 GitHub 读，仓库里存一份备用。 */

const user = (login, id = 1) => ({ login, id, type: 'User' })
const commit = (author, parents = 1) => ({ author, parents: Array(parents).fill({}) })

test('贡献者：按提交的作者归到账号，多的在前；合并操作、机器人、没有关联账号的不算', () => {
  const people = tally([
    commit(user('b', 2)), commit(user('a', 1)), commit(user('c', 3)), commit(user('c', 3)),
    commit(user('merger'), 2), commit({ login: 'dependabot[bot]', id: 9, type: 'Bot' }), commit(null), commit(user('../x')),
  ])
  assert.deepEqual(people, [{ login: 'c', id: 3 }, { login: 'a', id: 1 }, { login: 'b', id: 2 }])
})

test('贡献者：提交翻完所有页；名字或头像读不到，用上一次的顶着', async () => {
  const pages = [Array.from({ length: 100 }, () => commit(user('old', 1))), [commit(user('new', 2)), commit(user('blank', 3))]]
  const getJson = async (url) => {
    const page = new URL(url).searchParams.get('page')
    if (page) return pages[page - 1]
    if (url.endsWith('/users/new')) return { name: '  新\u200B人 ' }
    if (url.endsWith('/users/blank')) return { name: null }
    throw new Error('连不上')
  }
  const saveAvatar = async (login) => {
    if (login === 'new') return '/images/contributors/new.webp'
    throw new Error('连不上')
  }
  const before = [{ login: 'old', name: '老朋友', avatar: '/images/contributors/old.webp' }]
  assert.deepEqual(await collect({ getJson, saveAvatar, before }), [
    { login: 'old', name: '老朋友', avatar: '/images/contributors/old.webp' },
    { login: 'blank', name: 'blank', avatar: null },
    { login: 'new', name: '新人', avatar: '/images/contributors/new.webp' },
  ])
})

test('贡献者：提交没读全就算失败，不拿少了人的名单去换', async () => {
  const saveAvatar = async () => null
  await assert.rejects(collect({ getJson: async () => { throw new Error('连不上') }, saveAvatar }), /连不上/)
  await assert.rejects(collect({ getJson: async () => [], saveAvatar }), /没有读到任何提交/)
})

test('贡献者：手写的资料盖过 GitHub 上的，其他人都叫贡献者', () => {
  const [lead, other] = toContributors([{ login: 'x', name: 'X', avatar: null }, { login: 'y', name: 'Y', avatar: null }], { x: { name: '甲', role: '项目负责人' } })
  assert.deepEqual([lead.name, lead.role, lead.url], ['甲', '项目负责人', 'https://github.com/x'])
  assert.deepEqual([other.name, other.role], ['Y', '贡献者'])
})

test('贡献者：仓库里备用的那一份能直接用', () => {
  assert.ok(contributors.length)
  assert.equal(new Set(contributors.map((p) => p.login)).size, contributors.length)
  for (const { login, name, avatar } of contributors) {
    assert.ok(name, login)
    if (avatar) assert.ok(existsSync(new URL(`../../docs/public${avatar}`, import.meta.url)), avatar)
  }
  for (const login of Object.keys(NOTES)) assert.ok(contributors.some((p) => p.login === login), `手写资料里的 ${login} 不在名单里`)
})

test('贡献者：部署前先读一次名单，再构建', () => {
  const deploy = readFileSync(new URL('../../.github/workflows/deploy.yml', import.meta.url), 'utf8')
  const at = (command) => deploy.indexOf(`run: npm run ${command}`)
  assert.ok(at('docs:contributors') > 0 && at('docs:contributors') < at('docs:build'))
})
