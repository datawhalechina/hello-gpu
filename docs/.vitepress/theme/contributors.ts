/**
 * 贡献者名单。
 *
 * 名单本身在 contributors.json，由 scripts/fetch-contributors.mjs 从 GitHub 读。网站每次部署前都会重新读一次，
 * 有新的贡献者不用改代码；这里只补 GitHub 上没有的资料。
 */
import list from './contributors.json' with { type: 'json' }

/** 手写的资料，键是 GitHub 账号名：想换个写法的名字、要写明的身份。 */
export const NOTES: Record<string, { name?: string; role?: string; affiliation?: string }> = {
  'Weihong-Liu': { role: '项目负责人', affiliation: 'Datawhale 成员' },
}

export interface Contributor {
  login: string
  name: string
  role: string
  affiliation?: string
  url: string
  /** 头像在本站的路径；没读到头像时是 null，页面上用名字的第一个字代替。 */
  avatar: string | null
}

export function toContributors(people: Pick<Contributor, 'login' | 'name' | 'avatar'>[], notes = NOTES): Contributor[] {
  return people.map((p) => ({ ...p, role: '贡献者', url: `https://github.com/${p.login}`, ...notes[p.login] }))
}

/** 提交多的在前。 */
export const contributors = toContributors(list.people)

export const contributorsUrl = 'https://github.com/datawhalechina/hello-gpu/graphs/contributors'
export const contributeUrl = 'https://github.com/datawhalechina/hello-gpu/blob/dev/CONTRIBUTING.md'
