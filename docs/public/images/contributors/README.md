# 贡献者头像

这里的头像由 `npm run docs:contributors`（`scripts/fetch-contributors.mjs`）从 GitHub 公开主页下载，缩到最多 320 px、转成 WebP，
文件名是小写的 GitHub 账号名。头像属于各位贡献者本人，只用来在首页标明是谁，不是站点的素材。

网站每次部署前都会重新读一次名单和头像，不用手动添加。仓库里存的是备用的一份：本地预览用它，部署时连不上 GitHub 也用它。
名单在 `docs/.vitepress/theme/contributors.json`，手写的名字和身份在 `docs/.vitepress/theme/contributors.ts`。
