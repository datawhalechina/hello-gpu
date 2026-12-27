export const atlasVendors = [
  {
    id: 'amd',
    name: 'AMD',
    status: '已开放',
    title: '一条时间线，纵览架构演进。',
    description: '从早期 Radeon、TeraScale、GCN，到 RDNA、CDNA 与 Ryzen 核显；沿统一时间线由整卡逐层深入封装、芯片阵列与计算单元。',
    detail: '统一时间线 · 芯片拓扑 · 性能演进',
    href: '/atlas/amd/',
    action: '开始探索',
    standalone: true,
    /** 时间线上一共几款；打开图谱看顶上的「33 / 35」。 */
    products: 35,
    preview: { src: '/atlas-previews/amd-rx9070xt.webp', width: 1200, height: 700 },
  },
] as const
