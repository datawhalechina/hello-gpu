/**
 * 实验室 Notebook 的目录名和文件名（07 第 3 节）：带关卡编号，在 GitHub 和 JupyterLab 里按关卡顺序排。
 * 网页（lab.ts）和生成脚本（nb-build.mjs）共用这一份，两边的路径不会不一致。
 *
 * - 关卡：2-9 的 softmax 是 notebooks/2-forge/2-09-softmax/2-09-softmax-hip.ipynb。编号补成两位：按字符排序时，
 *   不补零的 2-10 会排到 2-2 前面。Boss 关没有数字编号，写成 2-boss：字母排在数字后面，正好在最后。
 * - 副本没有编号：notebooks/dungeon/<slug>/<slug>-hip.ipynb。
 */
export interface NotebookPlace {
  /** 区域那一层目录：2-forge、3-trial；副本是 dungeon。 */
  folder: string
  /** 这一关的目录名，也是文件名的开头：2-09-softmax；副本是 slug。 */
  base: string
}

/** 区域的目录名：prefix 是 outline.json 里区域的编号。 */
export function zoneFolder(zone: { id: string; prefix: string }): string {
  return `${zone.prefix}-${zone.id}`
}

/** 关卡的 Notebook 放在哪：code 是「2-9」或「Boss」。 */
export function stagePlace(zone: { id: string; prefix: string }, stage: { code: string; slug: string }): NotebookPlace {
  const number = /^\d+-(\d+)$/.exec(stage.code)?.[1]
  return {
    folder: zoneFolder(zone),
    base: [zone.prefix, ...(number ? [number.padStart(2, '0')] : []), stage.slug].join('-'),
  }
}

/** Notebook 所在的目录（仓库里的路径，末尾不带斜杠）。 */
export function placeDir(place: NotebookPlace): string {
  return `notebooks/${place.folder}/${place.base}`
}

/** 文件名：分路线的带 -hip、-triton，共用的不带。 */
export function placeFile(place: NotebookPlace, route: string): string {
  return `${place.base}${route === 'shared' ? '' : `-${route}`}.ipynb`
}
