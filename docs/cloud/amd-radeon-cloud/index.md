---
title: AMD Radeon Cloud
description: AMD Radeon Cloud 简介、HELLO GPU 模板入口与完整教程链接
---

# AMD Radeon Cloud

AMD Radeon Cloud 是 AMD AI 开发者计划中文站提供的 GPU 云平台，显卡主要是 AMD Radeon PRO W7900D。手边没有 AMD 显卡时，可以在浏览器里用它运行本教程的 Notebook。

[登录 / 注册](https://developer.amd.com.cn/login?source=91kadjjnI) ｜ [进入控制台](https://developer.amd.com.cn/radeon/?source=91kadjjnI) ｜ [打开 HELLO GPU 模板](https://developer.amd.com.cn/radeon/templates/5845/preview?source=91kadjjnI)

## 用它学本教程

1. 登录并兑换算力积分，步骤见[算力获取](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-compute-credits)。
2. 打开 [HELLO GPU 模板](https://developer.amd.com.cn/radeon/templates/5845/preview?source=91kadjjnI)，点「一键启动」。模板已经配好 ROCm 版 PyTorch 和本教程仓库。
3. 按[实验环境指南](/handbook/setup/#radeon-cloud)跑一次环境检查，再开始做实验。

::: warning 用完销毁实例
实例运行期间会持续扣积分，闲置也扣。模板默认使用临时工作区，销毁前先下载要保留的文件。
:::

## 完整教程

平台的操作步骤、截图和计费规则统一在 hello-rocm 维护：

| 教程 | 内容 |
| --- | --- |
| [使用指南](https://datawhalechina.github.io/hello-rocm/zh/cloud/amd-radeon-cloud) | 平台导航，第一次用怎么选 |
| [算力获取](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-compute-credits) | 注册登录、积分兑换、扣费规则 |
| [容器启动](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-containers) | 镜像选择、持久化存储、JupyterLab 与 SSH |
| [作品集](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-templates) | HELLO GPU 等合作项目的模板 |
| [Token Factory](https://datawhalechina.github.io/hello-rocm/zh/cloud/radeon-token-factory) | 不开实例，直接调用在线模型 API |

---

[← 云算力资源](../) ｜ [AUP Learning Cloud](../aup-learning-cloud/)
