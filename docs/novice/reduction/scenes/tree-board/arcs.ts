import type { StepPairItem } from '../../stepDetail.ts'

/**
 * 在货架 DOM 上绘制当前拍或当前段的动态配对弧线（host 是货架板根元素；stageAttr 对应模板里的 data-tb-stage / data-tb-svg；
 * animate 为 false 时不画沿曲线飞行的圆点，用于减弱动效）：
 * - if 筛选拍：画虚线预告弧（即将配对）；
 * - += 相加拍：画实线箭头 + 沿曲线飞行的脉冲流光圆点（从右格 box[t+s] 汇入左格 box[t]）；
 * - 第 6 轮（s=32）：画横跨左右半区的高拱合拢桥，并标注具体算式或取早/空读告警。
 */
export function drawPairArcs(host: HTMLElement, stageAttr: string, pairs: readonly StepPairItem[], blockIdx: number, animate: boolean) {
  const stage = host.querySelector<HTMLElement>(`[data-tb-stage="${stageAttr}"]`)
  const svg = host.querySelector<SVGSVGElement>(`[data-tb-svg="${stageAttr}"]`)
  if (!stage || !svg) return
  if (!pairs.length) {
    svg.innerHTML = ''
    return
  }
  const sRect = stage.getBoundingClientRect()
  if (!sRect.width) return

  const blkStroke = `var(--hg-group-${blockIdx % 6})`
  const centerOf = (idx: number) => {
    const el = stage.querySelector<HTMLElement>(`[data-slot="${idx}"]`)
    if (!el) return null
    const r = el.getBoundingClientRect()
    return {
      x: r.left - sRect.left + r.width / 2,
      y: r.top - sRect.top + r.height / 2,
      top: r.top - sRect.top,
      left: r.left - sRect.left,
    }
  }

  const uid = `${stageAttr}-${blockIdx}`
  const defs = `<defs>
    <marker id="tb-ok-${uid}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--hg-accent)" />
    </marker>
    <marker id="tb-blk-${uid}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="${blkStroke}" />
    </marker>
    <marker id="tb-err-${uid}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1.5 L 8.5 5 L 1 8.5 z" fill="var(--hg-error)" />
    </marker>
  </defs>`

  const paths: string[] = []
  let badge = ''

  // 限制同时运动的脉冲点数（比如 32 对时每 2 对画一个流光圆点，既灵动又不杂乱；<=16 对时每一对都有圆点）
  const dotStep = pairs.length > 16 ? 2 : 1

  pairs.forEach((p, idx) => {
    const fromPt = p.oob
      ? { x: sRect.width - 6, y: 18, top: 8, left: sRect.width - 12 }
      : centerOf(p.readIdx)
    const toPt = centerOf(p.writeIdx)
    if (!fromPt || !toPt) return

    const bad = p.early || p.unput || p.oob
    const stroke = bad ? 'var(--hg-error)' : (p.crossWave ? 'var(--hg-accent)' : blkStroke)
    const marker = bad ? `url(#tb-err-${uid})` : (p.crossWave ? `url(#tb-ok-${uid})` : `url(#tb-blk-${uid})`)
    const dash = p.preview ? 'stroke-dasharray="3 3"' : (bad ? 'stroke-dasharray="5 3"' : '')
    const opacity = p.preview ? '0.62' : '0.94'
    const width = p.crossWave || bad ? 2.4 : (p.preview ? 1.4 : 1.75)

    let dPath = ''
    if (p.crossWave || p.oob) {
      const midX = (fromPt.x + toPt.x) / 2
      const archY = Math.min(fromPt.top, toPt.top) - 20
      dPath = `M ${fromPt.x.toFixed(1)} ${(fromPt.top + 3).toFixed(1)} Q ${midX.toFixed(1)} ${archY.toFixed(1)} ${toPt.x.toFixed(1)} ${(toPt.top + 3).toFixed(1)}`
      if (stageAttr === 'single') {
        let text = ''
        if (p.oob) {
          text = `! 越界读：box[${p.readIdx}] 超出 64 格货架`
        } else if (p.early) {
          text = `! 取早了：box[${p.readIdx}]=${p.rhsVal ?? '?'} 还没算完`
        } else if (p.unput) {
          text = `? 空读：box[${p.readIdx}] 没人放过数`
        } else if (p.preview) {
          text = `预告跨小队合拢：t=0 即将取 box[${p.readIdx}](${p.rhsVal ?? ''}) 加进 box[${p.writeIdx}]`
        } else {
          text = `跨小队合拢：box[${p.writeIdx}](${p.lhsBefore ?? ''}) + box[${p.readIdx}](${p.rhsVal ?? ''}) ⇒ ${p.sumAfter ?? ''}`
        }
        const pillW = Math.max(236, Math.min(360, text.length * 9.2 + 24))
        const bg = bad ? '#DC2626' : '#0F766E'
        badge = `<g transform="translate(${midX.toFixed(1)}, ${Math.max(10, archY + 4).toFixed(1)})">
          <rect x="${(-pillW / 2).toFixed(1)}" y="-10" width="${pillW.toFixed(1)}" height="19" rx="9.5" fill="${bg}" />
          <text x="0" y="3.5" text-anchor="middle" fill="#FFFFFF" font-size="10.5" font-weight="700" font-family="var(--hg-font-mono)">${text}</text>
        </g>`
      }
    } else if (Math.abs(fromPt.y - toPt.y) < 6) {
      const span = Math.abs(fromPt.x - toPt.x)
      const lift = Math.min(18, 8 + span * 0.09)
      const midX = (fromPt.x + toPt.x) / 2
      dPath = `M ${fromPt.x.toFixed(1)} ${(fromPt.top + 4).toFixed(1)} Q ${midX.toFixed(1)} ${(fromPt.top - lift).toFixed(1)} ${(toPt.x + 2).toFixed(1)} ${(toPt.top + 4).toFixed(1)}`
    } else {
      const curveX = fromPt.left - 9
      const midY = (fromPt.y + toPt.y) / 2
      dPath = `M ${(fromPt.left + 4).toFixed(1)} ${fromPt.y.toFixed(1)} Q ${curveX.toFixed(1)} ${midY.toFixed(1)} ${(toPt.left + 4).toFixed(1)} ${(toPt.y + 3).toFixed(1)}`
    }

    paths.push(`<path d="${dPath}" fill="none" stroke="${stroke}" stroke-width="${width}" ${dash} marker-end="${marker}" opacity="${opacity}" />`)

    if (animate && !p.preview && idx % dotStep === 0) {
      const r = p.crossWave || bad ? 3.2 : 2.3
      const dur = p.wave > 0 && !p.crossWave ? '0.94s' : '0.68s'
      const begin = p.wave > 0 && !p.crossWave ? '0.12s' : '0s'
      paths.push(`<circle r="${r}" fill="${stroke}">
        <animateMotion dur="${dur}" begin="${begin}" repeatCount="indefinite" path="${dPath}" />
      </circle>`)
    }
  })

  if (!badge && stageAttr === 'single' && pairs.length > 0 && pairs[0].preview) {
    const midX = sRect.width / 2
    const txt = `if 筛出 ${pairs.length} 个线程 · 虚线预告下一拍即将配对的两格`
    badge = `<g transform="translate(${midX.toFixed(1)}, 10)">
      <rect x="-158" y="-9.5" width="316" height="18" rx="9" fill="var(--hg-ink)" opacity="0.86" />
      <text x="0" y="3" text-anchor="middle" fill="var(--hg-surface)" font-size="10" font-weight="700" font-family="var(--hg-font-mono)">${txt}</text>
    </g>`
  }

  svg.innerHTML = defs + paths.join('') + badge
}
