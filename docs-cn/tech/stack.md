# 技术栈

## 核心依赖

| 技术 | 版本 | 用途 |
|------|------|------|
| Python | 3.8.13 | 运行环境（严格版本要求） |
| Flask | 2.1.2 | Web 服务器，提供 HTTP 接口 |
| OpenAI Gym | 0.24.0 | 标准化 RL 环境接口 |
| PyTorch | 1.11.0 | 模型推理（图像特征、IL/RL 模型） |
| Transformers | 4.19.2 | BERT（选择模型）、BART（搜索模型） |
| pyserini | 0.17.0 | Lucene 搜索引擎 Python 封装 |
| rank_bm25 | 0.2.2 | BM25 备用搜索 |
| spaCy | 3.3.0 | NLP 处理（名词提取，用于类型奖励） |
| thefuzz | 0.19.0 | 模糊字符串匹配（属性/选项奖励） |
| BeautifulSoup4 | 4.11.1 | HTML 解析（Gym 文本环境） |
| Selenium | 4.2.0 | 浏览器自动化（HTML Gym 环境） |
| faiss-cpu | conda | 向量相似度搜索（图像特征） |
| openjdk | 11 (conda) | Lucene 运行时依赖 |

## ARM Mac 版本差异

| 包 | 标准版本 | ARM Mac 版本 |
|----|---------|-------------|
| Werkzeug | 随 Flask | 2.2.2（Flask 依赖） |
| numpy | 1.22.4 | 1.24.4 |
| transformers | 4.19.2 | 4.23.1 |
| PyYAML | 6.0 | 6.0.1 |
| spaCy | pip 安装 | conda 安装后从 requirements.txt 移除 |

## 关键技术选型说明

### 为什么用 Lucene 而不是 Elasticsearch？
- 轻量，无需独立服务，通过 pyserini 直接调用
- 索引文件存在本地 `search_engine/indexes/`
- 缺点：不支持实时更新，需重建索引

### 为什么用 Flask 而不是 FastAPI？
- 项目发布于 2022 年，Flask 更成熟
- 主要用于 HTML 渲染（Jinja2 模板），不是纯 API 服务
- 整合到现代平台时建议换成 FastAPI

### Gym 环境的两种模式

```python
# 文本模式（推荐用于训练）
env = gym.make('WebAgentTextEnv-v0', observation_mode='text')
# observation 是纯文本，速度快，无需浏览器

# HTML 模式（用于真实渲染测试）
env = gym.make('WebAgentSiteEnv-v0')
# observation 是完整 HTML，需要 ChromeDriver
```

### 搜索引擎索引规模

| 索引目录 | 商品数量 | 对应参数 |
|---------|---------|---------|
| `indexes_100` | 100 | `num_products=100` |
| `indexes_1k` | 1,000 | `num_products=1000` |
| `indexes_100k` | 100,000 | `num_products=100000` |
| `indexes` | 全量 | `num_products=None` |
