/**
 * 陪学存在这台设备上的东西，放在一个小的 IndexedDB 里：加密过的 Key（vault.ts）和聊过的（chats.ts）。
 * 不和进度存档一起放 localStorage：那里一共只有 5 MB 左右，聊天多了会把进度挤得存不进去；加密用的钥匙也只有这里能放。
 *
 * 浏览器不让用（关了存储、无痕模式的限制、空间满了）时，这里的函数都会抛错，由调用的地方决定怎么退一步。
 */
export type StoreName = 'vault' | 'chats' | 'talks'

let opened: Promise<IDBDatabase> | undefined

function open(): Promise<IDBDatabase> {
  opened ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('hg-companion', 1)
    request.onupgradeneeded = () => {
      request.result.createObjectStore('vault')
      request.result.createObjectStore('chats', { keyPath: 'id' })
      request.result.createObjectStore('talks')
    }
    request.onsuccess = () => {
      const db = request.result
      // 别的标签页要升级或删掉它：让路，下次用到再打开
      db.onversionchange = () => {
        db.close()
        opened = undefined
      }
      db.onclose = () => { opened = undefined }
      resolve(db)
    }
    request.onerror = () => reject(request.error)
    request.onblocked = () => reject(new Error('blocked'))
  }).catch((error) => {
    opened = undefined
    throw error
  })
  return opened
}

/** 在一个事务里做完几件事，全写进去了才算完。work 里用 done 交出结果。 */
export async function inDb<T = void>(stores: StoreName[], mode: IDBTransactionMode, work: (store: (name: StoreName) => IDBObjectStore, done: (value: T) => void) => void): Promise<T> {
  const db = await open()
  return new Promise<T>((resolve, reject) => {
    const tx = db.transaction(stores, mode)
    let out: T
    tx.oncomplete = () => resolve(out)
    tx.onabort = () => reject(tx.error)
    work((name) => tx.objectStore(name), (value) => { out = value })
  })
}
