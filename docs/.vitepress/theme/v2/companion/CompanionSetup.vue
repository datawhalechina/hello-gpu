<script setup lang="ts">
/**
 * 叫醒小核：选厂商（名单里没有就自己加一家：名称、地址、协议），粘贴自己的 Key，写上模型名。
 * 「获取模型」只是帮忙：把厂商的名单要来，点一个就行。不一定要得到，要不到也不影响叫醒；读者自己写的模型名，名单来了也不改。
 * 模型名还空着时，粘贴完 Key 会先悄悄要一次名单；已经填了就不要。
 * Key 默认加密记在这台设备上（vault.ts）；读者可以不记，浏览器不给加密的网址上只能不记。
 */
import { computed, nextTick, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { withBase } from 'vitepress'
import { listModels, type Problem } from '@course/companion/client.ts'
import { SAMPLE_PATH } from '@course/companion/sample.ts'
import { problemsOf, settingsFrom, type CompanionForm, type FieldProblem } from '@course/companion/settings.ts'
import { canKeep } from '@course/companion/vault.ts'
import { basesOf, glmAt, trimBase, VENDORS, vendorOf, WIRES } from '@course/companion/vendors.ts'
import CpIcon from './CpIcon.vue'
import ProblemCard from './ProblemCard.vue'
import { awake, dropCustom, editing, greet, prefs, settings, wake, want } from './store.ts'

const emit = defineEmits<{ done: [] }>()

/** 新加的一家用的编号 */
const NEW = `custom-${Date.now().toString(36)}`
const mine = (id: string) => prefs.customs.find((c) => c.id === id)
const known = (id = '') => (vendorOf(id) || mine(id) ? id : '')

const form = reactive<CompanionForm>({ vendor: known(settings.value?.vendor) || known(prefs.vendor) || 'deepseek', name: '', wire: 'openai', baseUrl: '', model: '', key: '' })
const locked = canKeep()
const keep = ref(locked && prefs.keep)
const host = location.host
/** 确认过的地址：拿到过模型列表，或者以前用过。照原样用，不再替读者补版本号 */
let sure = ''

const models = ref<string[]>([])
/** 名单摊开着 */
const open = ref(false)
/** 正在框里打字：名单只留对得上的 */
const typing = ref(false)
const loading = ref(false)
const note = ref('')
const problem = ref<Problem | null>(null)
const wrong = ref<FieldProblem[]>([])
const keyBox = ref<HTMLInputElement | null>(null)
const nameBox = ref<HTMLInputElement | null>(null)
const modelBox = ref<HTMLInputElement | null>(null)
const list = ref<HTMLElement | null>(null)
const mainButton = ref<HTMLButtonElement | null>(null)
const formEl = ref<HTMLFormElement | null>(null)

/** 展开全部厂商 */
const all = ref(false)
const picked = computed(() => vendorOf(form.vendor))
const few = computed(() => VENDORS.filter((v) => v.common || v.id === form.vendor))
interface Choice {
  id: string
  name: string
  by?: string
}
const groups = computed<{ name: string; list: Choice[] }[]>(() => {
  const own: Choice[] = [...prefs.customs, { id: NEW, name: '自定义' }]
  return all.value
    ? [{ name: '国内', list: VENDORS.filter((v) => v.group === 'cn') }, { name: '国外', list: VENDORS.filter((v) => v.group === 'intl') }, { name: '自己加', list: own }]
    : [{ name: '', list: [...few.value, ...own] }]
})
const listed = computed(() => {
  const words = typing.value ? form.model.trim().toLowerCase() : ''
  return models.value.filter((m) => m.toLowerCase().includes(words)).slice(0, 80)
})
const wrongIn = (field: FieldProblem['field']) => wrong.value.find((w) => w.field === field)?.message ?? ''

let control: AbortController | null = null
onBeforeUnmount(() => control?.abort())

/** 厂商、地址、协议或 Key 变了：旧的名单和报错不算数了。 */
function clear() {
  control?.abort()
  loading.value = open.value = typing.value = false
  models.value = []
  note.value = ''
  problem.value = null
  wrong.value = []
}

/** 换厂商时要留下的 Key：只有自己填的地址认出是名单里的那家时才有 */
let kept = ''
watch(() => form.vendor, (id) => {
  const own = mine(id)
  sure = own?.baseUrl ?? ''
  Object.assign(form, {
    name: own?.name ?? '', wire: own?.wire ?? 'openai', baseUrl: sure,
    key: kept || (settings.value?.vendor === id ? settings.value.key : ''), model: prefs.models[id] ?? '',
  })
  kept = ''
  clear()
}, { immediate: true })
watch(() => form.baseUrl, (typed) => {
  const vendor = picked.value ? undefined : glmAt(typed)
  if (!vendor) return
  kept = form.key
  form.vendor = vendor.id
  void nextTick(() => keyBox.value?.focus({ preventScroll: true }))
}, { immediate: true })
/** 地址是我们补全的，不是读者改的 */
let ours = false
watch(() => [form.wire, form.baseUrl, form.key], () => {
  if (ours) ours = false
  else clear()
})
watch(() => form.model, () => { wrong.value = wrong.value.filter((w) => w.field !== 'model') })

/** 用鼠标或手指点了一家：名单收起来，接着往下填。键盘上下选时不收；读者手快，已经点进别的框了，就不抢光标。 */
function chosen(id: string) {
  setTimeout(() => {
    all.value = false
    void nextTick(() => {
      if (innerWidth < 768 || document.activeElement?.matches('input:not([type=radio])')) return
      ;(id === NEW ? nameBox.value : keyBox.value)?.focus({ preventScroll: true })
    })
  })
}

/** 填好的设置；确认过的地址不动它。 */
function filled() {
  const s = settingsFrom(form)
  return picked.value || !sure || trimBase(form.baseUrl) !== sure ? s : { ...s, baseUrl: sure }
}

/** quietly：刚粘贴完 Key 自动要的那次，不是读者点的：填了模型就不要；要不到就算了，只有 Key 不对才说。 */
async function getModels(quietly = false) {
  const s = filled()
  const missing = problemsOf(s, false)
  if (quietly && (missing.length || s.model || picked.value?.list === 'no')) return
  clear()
  wrong.value = missing
  if (missing.length) return
  if (picked.value?.list === 'no') {
    note.value = `${picked.value.name}的模型列表网页读不到，照控制台里的名字填。`
    modelBox.value?.focus({ preventScroll: true })
    return
  }
  const now = control = new AbortController()
  loading.value = true
  const result = await listModels(s, now.signal, undefined, picked.value?.lists ?? (picked.value || s.baseUrl === sure ? [s.baseUrl] : basesOf(form.baseUrl, form.wire)))
  if (now.signal.aborted) return
  loading.value = false
  if (result.ok && result.models.length) {
    // 地址补全了就写回框里，读者看得见最后用的是哪个
    if (!picked.value) {
      ours = form.baseUrl !== result.baseUrl
      form.baseUrl = sure = result.baseUrl
    }
    models.value = result.models
    const typed = form.model.trim()
    if (!typed && result.models.length === 1) form.model = result.models[0]
    else if (typed && !quietly && !result.models.includes(typed)) note.value = `名单里没有「${typed}」，不改就照你写的用。`
    // 等名单的时候读者自己写好了，就不打扰
    open.value = quietly ? !form.model : result.models.length > 1
    await nextTick()
    list.value?.scrollIntoView({ block: 'nearest' })
  } else if (quietly && (result.ok || result.status !== 401)) {
    return
  } else if (result.ok || [404, 405, 501].includes(result.status)) {
    note.value = '这个接口没有模型列表，模型名自己填。'
    modelBox.value?.focus({ preventScroll: true })
  } else {
    problem.value = result.status === 401 ? result.problem : { ...result.problem, fix: `${result.problem.fix}名单要不到，也可以自己填模型名，直接叫醒试试。` }
  }
}

const pasted = () => setTimeout(() => getModels(true))

/** 点进模型框，或者按向下键：摊开整张名单。 */
function unfold() {
  typing.value = false
  open.value = models.value.length > 0
}

/** 名单里点中了一个：收起来，再按回车就是叫醒。 */
const took = () => setTimeout(() => {
  open.value = typing.value = false
  mainButton.value?.focus({ preventScroll: true })
})

/** 在模型框里按回车：名单里只有一个对得上，就填它；再按一次才是叫醒。 */
function settle() {
  if (!open.value) return submit()
  if (typing.value && listed.value.length === 1) form.model = listed.value[0]
  open.value = typing.value = false
}

/** 名字只写了一半，提醒过一次；再按就照写的用（名单不一定全） */
let warned = ''
function submit() {
  const s = filled()
  wrong.value = problemsOf(s)
  const half = !!s.model && models.value.some((m) => m.includes(s.model)) && !models.value.includes(s.model)
  if (half && warned !== s.model) {
    warned = s.model
    wrong.value.push({ field: 'model', message: `名单里没有「${s.model}」。在名单里点一个，或者再按一次，就照你写的用。` })
    unfold()
  }
  if (!wrong.value.length) {
    void wake(s, keep.value)
    void greet()
    emit('done')
    return
  }
  void nextTick(() => formEl.value?.querySelector<HTMLInputElement>('[aria-invalid=true]')?.focus())
}

function cancel() {
  editing.value = false
  emit('done')
}
</script>

<template>
  <form ref="formEl" class="hg-cp__setup" autocomplete="off" novalidate @submit.prevent="submit">
    <h3>{{ awake ? '换一个大模型' : '接上你自己的大模型' }}<button type="button" :aria-expanded="all" @click="all = !all">{{ all ? '收起' : `全部 ${VENDORS.length} 家` }}</button></h3>

    <div v-for="group in groups" :key="group.name" class="hg-cp__vendors" role="radiogroup" :aria-label="group.name || '厂商'">
      <span v-if="group.name" class="hg-cp__group">{{ group.name }}</span>
      <label v-for="v in group.list" :key="v.id" class="hg-cp__vendor" :class="{ 'is-on': form.vendor === v.id, 'is-more': v.id === NEW }" :title="v.by" @pointerup="chosen(v.id)">
        <input v-model="form.vendor" type="radio" name="hg-cp-vendor" :value="v.id"><CpIcon v-if="v.id === NEW" name="plus" :size="13" />{{ v.name }}
      </label>
    </div>

    <div v-if="!picked" class="hg-cp__cols is-own">
      <label class="hg-cp__field">
        <span>名称</span>
        <input ref="nameBox" v-model="form.name" type="text" placeholder="公司网关" maxlength="20" autocomplete="off">
      </label>
      <label class="hg-cp__field">
        <span>接口地址<button v-if="mine(form.vendor)" type="button" @click="dropCustom(form.vendor); form.vendor = NEW">删掉这家</button></span>
        <input v-model="form.baseUrl" type="url" inputmode="url" placeholder="https://…/v1" autocomplete="off" autocapitalize="off" spellcheck="false" :aria-invalid="!!wrongIn('baseUrl')">
        <em v-if="wrongIn('baseUrl')">{{ wrongIn('baseUrl') }}</em>
      </label>
      <fieldset class="hg-cp__field">
        <legend>协议</legend>
        <div class="hg-cp__wires">
          <label v-for="w in WIRES" :key="w.id" :class="{ 'is-on': form.wire === w.id }" :title="`请求发到：地址 + ${w.path}`"><input v-model="form.wire" type="radio" name="hg-cp-wire" :value="w.id">{{ w.name }}</label>
        </div>
      </fieldset>
    </div>

    <div class="hg-cp__cols">
      <label class="hg-cp__field">
        <span>API Key<a v-if="picked" :href="picked.keyUrl" target="_blank" rel="noreferrer noopener" :title="picked.by ?? picked.name">去拿 Key<CpIcon name="out" :size="13" /></a></span>
        <input ref="keyBox" v-model="form.key" type="password" autocomplete="off" :placeholder="picked?.keyHint ?? '粘贴你自己的 Key'" autocapitalize="off" spellcheck="false" :aria-invalid="!!wrongIn('key')" @paste="pasted">
        <em v-if="wrongIn('key')">{{ wrongIn('key') }}</em>
      </label>

      <div class="hg-cp__field">
        <span><label for="hg-cp-model">模型</label></span>
        <div class="hg-cp__row">
          <input
            id="hg-cp-model" ref="modelBox" v-model="form.model" type="text" autocomplete="off" autocapitalize="off" spellcheck="false"
            :placeholder="models.length ? `在 ${models.length} 个里找，要会用工具的` : '自己填，或点右边挑'" :aria-invalid="!!wrongIn('model')"
            @input="typing = true; open = models.length > 0" @focus="unfold" @click="unfold" @keydown.down="unfold" @keydown.enter.prevent="settle"
          >
          <button type="button" :disabled="loading" @click="getModels()">{{ loading ? '获取中…' : '获取模型' }}</button>
        </div>
        <div v-if="open" ref="list" class="hg-cp__models" role="radiogroup" aria-label="模型">
          <label v-for="m in listed" :key="m" :class="{ 'is-on': form.model === m }" @pointerup="took"><input v-model="form.model" type="radio" name="hg-cp-model" :value="m" @change="typing = false" @keydown.enter.prevent="settle">{{ m }}</label>
          <p v-if="!listed.length">名单里没有叫这个的，会照你写的用。</p>
        </div>
        <em v-if="wrongIn('model')">{{ wrongIn('model') }}</em>
        <p v-else-if="note" class="hg-cp__note" role="status">{{ note }}</p>
      </div>
    </div>

    <ProblemCard v-if="problem" :problem="problem" />

    <div class="hg-cp__go">
      <button ref="mainButton" type="submit" class="hg-cp__main">{{ awake ? '就用它' : '叫醒小核' }}</button>
      <button v-if="awake" type="button" class="hg-cp__chip" @click="cancel">不改了</button>
      <a v-else class="hg-cp__chip" :href="withBase(SAMPLE_PATH)" @click="want('sample')">先看一段示例</a>
      <label v-if="locked" class="hg-cp__keep"><input v-model="keep" type="checkbox">记住 Key，下次不用再填</label>
      <p v-else class="hg-cp__note">这个网址不是 https，浏览器不给加密，Key 只能留在这个标签页。</p>
    </div>

    <details class="hg-cp__fine">
      <summary>Key 存在哪，会发什么出去</summary>
      <p>记住的 Key 加密以后存在这台设备的浏览器里，不进导出的存档；不记住，就只留在这个标签页，关掉就没了。加密以后，翻看浏览器存储的人看不出 Key；能用这个浏览器的人、把浏览器数据整个拷走的人，还有 {{ host }} 上的其他网页，加密挡不住。公用电脑上别记住，最好用一个设了额度上限的 Key。</p>
      <p>提问时 Key 直接发给你选的厂商，不经过本站。一起发的有：你的问题、选中的内容、这一段前面聊过的、这一页的正文和你在里面写的代码、你在这一关试了几次和报错。学习进度、GPU 卡片不会发。</p>
      <p>聊过的只存在这台设备上，也不进导出的存档。</p>
    </details>
  </form>
</template>
