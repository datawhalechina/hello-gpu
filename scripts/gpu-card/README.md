# 首页「GPU 图谱」的显卡模型

首页那张从整卡拆到一个 WGP 的显卡，是这里搭好模型、离线渲染成图的。网页上只放图，不加载 3D 引擎。没有用到外部素材。

| 文件 | 作用 |
| --- | --- |
| `textures.mjs` | 画电路板和基板的贴图，顺手把字体放到一起 |
| `card.py` | Blender 模型、灯光、镜头；渲染 58 张透明底的图，并算出标注的点落在画面哪里 |
| `pack.py` | 压成 AVIF 和图文版用的 WebP，写出 `atlas-shots.json` |

这是示意模型：外形是自己设计的，芯片里各种单元的个数对得上 RX 9070 XT（4 个着色器引擎、32 个 WGP、64 个 CU、4096 个 lane），大小、位置和颜色是为了看得清楚，不是真实版图。

## 重新渲染

在仓库根目录运行，中间文件都在 `scripts/gpu-card/build/`（不进仓库）。

```bash
npm install --no-save playwright@1.65.0     # 画贴图用，网站本身不需要
npx playwright install chromium            # 画贴图用的浏览器，装过就跳过
node scripts/gpu-card/textures.mjs
blender -b --factory-startup -P scripts/gpu-card/card.py
python scripts/gpu-card/pack.py scripts/gpu-card/build/final docs/public/home/atlas docs/.vitepress/theme/v2/home/atlas-shots.json
```

- 用的是 Blender 5.3.1。`card.py` 里写的是 AMD 显卡（HIP）；换别的显卡改 `setup()` 里的 `compute_device_type`。
- 在 RX 9070 XT 上渲染全部图几分钟。先看小样：`… card.py -- --only card,z2 --scale 0.5`。
- `--only none` 不渲染，只重新算标注的点。
- `pack.py` 要 Pillow 11.3 以上和 numpy。

改了镜头、`SIZES` 或 `FRAMES`，`pack.py` 和 `docs/.vitepress/theme/v2/home/atlasPath.ts` 里的同名常量要一起改；`npm test` 会检查网页这边对不对得上。
