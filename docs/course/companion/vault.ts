/**
 * 记住 Key：加密以后存在这台设备的浏览器里，下次打开不用再填。
 *
 * 每存一次换一把新钥匙（AES-GCM，256 位）。钥匙标了「不能导出」，由浏览器保管：网页的代码只能请浏览器用它解密，看不到钥匙本身。
 * 挡得住：在开发者工具里翻看存储、截图、把看到的内容抄走，都看不出 Key。
 * 挡不住：能用这个浏览器的人；把浏览器的数据目录整个拷走的人（Chrome 把钥匙的内容也写在同一个目录里，试过，解得开）；
 * 同一个来源的网页（见 settings.ts 开头）。所以读者可以选不记住，也随时能忘掉。
 */
import { inDb } from './db.ts'
import { settingsOf, type CompanionSettings } from './settings.ts'

export interface Sealed {
  key: CryptoKey
  iv: Uint8Array<ArrayBuffer>
  data: ArrayBuffer
}

const NAME = 'AES-GCM'

/** 浏览器只在 https 和本机地址上给加密；不给就没法记住，只能在这个标签页里用。关了存储时，取 indexedDB 本身就可能报错。 */
export function canKeep(): boolean {
  try {
    return !!globalThis.crypto?.subtle && !!globalThis.indexedDB
  } catch {
    return false
  }
}

export async function seal(value: unknown): Promise<Sealed> {
  const key = await crypto.subtle.generateKey({ name: NAME, length: 256 }, false, ['encrypt', 'decrypt'])
  const iv = crypto.getRandomValues(new Uint8Array(12))
  return { key, iv, data: await crypto.subtle.encrypt({ name: NAME, iv }, key, new TextEncoder().encode(JSON.stringify(value))) }
}

/** 内容被改过、钥匙对不上时抛错。 */
export async function unseal({ key, iv, data }: Sealed): Promise<unknown> {
  return JSON.parse(new TextDecoder().decode(await crypto.subtle.decrypt({ name: NAME, iv }, key, data)))
}

/** 存不住（浏览器不给加密、关了存储、空间满了）返回 false。 */
export async function keepKey(s: CompanionSettings): Promise<boolean> {
  try {
    const sealed = await seal(s)
    await inDb(['vault'], 'readwrite', (store) => store('vault').put(sealed, 'settings'))
    return true
  } catch {
    return false
  }
}

export async function recallKey(): Promise<CompanionSettings | null> {
  try {
    const sealed = await inDb<Sealed | undefined>(['vault'], 'readonly', (store, done) => {
      const request = store('vault').get('settings')
      request.onsuccess = () => done(request.result)
    })
    return sealed ? settingsOf(await unseal(sealed)) : null
  } catch {
    return null
  }
}

export async function dropKey() {
  try {
    await inDb(['vault'], 'readwrite', (store) => store('vault').clear())
  } catch { /* 本来就没存进去 */ }
}
