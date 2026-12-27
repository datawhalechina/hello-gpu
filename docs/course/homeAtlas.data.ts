/** 首页「GPU 图谱」的构建时数据（VitePress 的数据加载器，同 homeProof.data.ts）：首页不用带上整张参数表。 */
import { atlasFacts, type AtlasFacts } from './homeAtlas.ts'

declare const data: AtlasFacts
export { data }

export default { watch: ['./hardware.json'], load: atlasFacts }
