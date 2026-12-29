/** OpenAI 的 Responses 接口，选了这种协议才下载。OpenAI 兼容的走 engine.ts，不用这个包。智谱的写法有几处不一样，一起放在这里。 */
export { createOpenAI } from '@ai-sdk/openai'
export { glmFetch } from './glm.ts'
