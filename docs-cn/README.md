# WebShop 中文文档

> WebShop 是普林斯顿大学 NLP 实验室开发的**电商购物仿真环境**，用于训练和评估能够理解自然语言指令、自主完成网页购物任务的 AI Agent。

## 文档目录

| 目录 | 内容 |
|------|------|
| [架构](architecture/overview.md) | 系统整体架构、模块划分、数据流 |
| [流程](flow/user-flow.md) | 用户交互流程、Agent 决策流程、奖励计算流程 |
| [主要技术](tech/stack.md) | 技术栈、搜索引擎、NLP 模型、Gym 接口 |
| [核心代码](core-code/engine.md) | 关键模块代码解析 |
| [整合方案](integration/target-platform.md) | 如何整合到 Target 平台 / 多电商平台 |

## 快速导航

- 想了解**系统是怎么工作的** → [架构总览](architecture/overview.md)
- 想了解**Agent 如何购物** → [交互流程](flow/user-flow.md)
- 想了解**奖励怎么算** → [奖励机制](flow/reward.md)
- 想了解**搜索怎么实现** → [搜索引擎](tech/search-engine.md)
- 想了解**如何接入 Target** → [整合方案](integration/target-platform.md)

## 项目背景

WebShop 解决的核心问题：**如何让 AI Agent 像人一样在电商网站上购物**。

- 输入：一段自然语言购物指令（如 "找一双黑色运动鞋，尺码 10，价格低于 80 美元"）
- 输出：Agent 自主完成搜索 → 浏览 → 选择规格 → 购买的全流程
- 评估：购买结果与目标的匹配度（0~1 分）
