# 系统架构总览

## 整体架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        WebShop 系统                              │
│                                                                   │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │   数据层      │    │   引擎层      │    │    接口层         │   │
│  │              │    │              │    │                  │   │
│  │ items_*.json │───▶│ engine.py    │───▶│ Flask Web App    │   │
│  │ items_ins_*  │    │ goal.py      │    │ (app.py :3000)   │   │
│  │ (商品+属性)   │    │ normalize.py │    │                  │   │
│  └──────────────┘    └──────┬───────┘    └────────┬─────────┘   │
│                             │                     │              │
│  ┌──────────────┐           │            ┌────────▼─────────┐   │
│  │  搜索引擎层   │           │            │   Gym 环境层      │   │
│  │              │◀──────────┘            │                  │   │
│  │ Lucene Index │                        │ WebAgentTextEnv  │   │
│  │ (pyserini)   │                        │ WebAgentSiteEnv  │   │
│  │ BM25 fallback│                        │ (OpenAI Gym)     │   │
│  └──────────────┘                        └────────┬─────────┘   │
│                                                   │              │
│  ┌────────────────────────────────────────────────▼──────────┐  │
│  │                      Agent 层                              │  │
│  │  Rule-based │ IL (BERT/BART) │ RL (PPO) │ IL+RL           │  │
│  └────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 模块说明

### 1. 数据层 (`data/`)

| 文件 | 说明 |
|------|------|
| `items_shuffle_1000.json` | 1000 个商品（开发用小数据集） |
| `items_shuffle.json` | 全量 118 万商品 |
| `items_ins_v2_1000.json` | 商品属性标注（1000 条） |
| `items_ins_v2.json` | 全量商品属性 |
| `items_human_ins.json` | 人工标注的购物指令（12,087 条） |

> **关键**：`items_shuffle` 是商品信息，`items_ins_v2` 是属性标注，`items_human_ins` 是人工指令。三个文件通过 `asin`（商品 ID）关联。

### 2. 引擎层 (`web_agent_site/engine/`)

| 文件 | 职责 |
|------|------|
| `engine.py` | 商品加载、搜索、HTML 渲染、动作解析 |
| `goal.py` | 目标生成（人工/合成）、奖励计算 |
| `normalize.py` | 颜色名称标准化（用于选项匹配） |

### 3. Flask Web 层 (`web_agent_site/app.py`)

5 个路由：

| 路由 | 功能 |
|------|------|
| `/<session_id>` | 首页，展示搜索框 + 购物指令 |
| `/search_results/<session_id>/<keywords>/<page>` | 搜索结果页 |
| `/item_page/<session_id>/<asin>/<keywords>/<page>/<options>` | 商品详情页 |
| `/item_sub_page/.../<sub_page>/...` | 商品子页（描述/特性/评论/属性） |
| `/done/<session_id>/<asin>/<options>` | 购买完成，计算奖励 |

### 4. Gym 环境层 (`web_agent_site/envs/`)

| 环境 | 说明 |
|------|------|
| `WebAgentTextEnv-v0` | 文本模式，内嵌 SimServer，无需浏览器 |
| `WebAgentSiteEnv-v0` | HTML 模式，需要 ChromeDriver，真实渲染 |

### 5. 搜索引擎 (`search_engine/`)

- 基于 **Apache Lucene**（通过 `pyserini` 调用）
- 索引构建：`convert_product_file_format.py` → `run_indexing.sh`
- 支持 4 种特殊搜索前缀：`<r>` 随机、`<a>` 按属性、`<c>` 按类别、`<q>` 按查询词

### 6. Baseline 模型 (`baseline_models/`)

| 模型 | 技术 | 用途 |
|------|------|------|
| Rule-based | 规则匹配 | 基线对比 |
| Search IL | BART Transformer | 生成搜索关键词 |
| Choice IL | BERT | 选择点击哪个商品/按钮 |
| RL | PPO | 端到端强化学习 |
| IL+RL | 混合 | 最佳效果 |

### 7. 迁移模块 (`transfer/`)

将在 WebShop 训练的 Agent 迁移到真实电商网站（Amazon、eBay）。

## 目录结构

```
WebShop/
├── web_agent_site/          # 核心应用
│   ├── app.py               # Flask 入口（用 python -m 启动）
│   ├── engine/              # 商品引擎、目标、奖励
│   ├── envs/                # Gym 环境定义
│   ├── templates/           # Jinja2 HTML 模板
│   ├── static/              # CSS/JS 静态资源
│   └── utils.py             # 路径配置（切换数据集在这里改）
├── search_engine/           # Lucene 索引构建
├── baseline_models/         # IL/RL 训练代码
├── transfer/                # 迁移到真实网站
├── data/                    # 数据文件（不入 git）
├── tests/                   # 单元测试
├── run_dev.sh               # 开发服务器
├── run_prod.sh              # 生产服务器
└── setup.sh / setup_arm.sh  # 环境安装
```
