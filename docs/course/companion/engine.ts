/**
 * 调大模型用的包：Vercel AI SDK。各家的流式回复、工具调用、思考内容写法不一样，由它统一成一种。
 * 约 125 KB（gzip），读者接上 Key 才下载（client.ts 里 import()），不进任何页面的首屏。
 * 只从这里引用，打包时用不到的部分会去掉。
 */
import { isStepCount, jsonSchema, streamText, tool } from 'ai'
import { createOpenAICompatible } from '@ai-sdk/openai-compatible'

export { createOpenAICompatible, isStepCount, jsonSchema, streamText, tool }
