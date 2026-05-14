# 用户交互流程 & Agent 决策流程

## 一、用户/Agent 完整购物流程

```
开始
  │
  ▼
[首页] /<session_id>
  │  展示：购物指令文本 + 搜索框
  │  动作：search[关键词]
  │
  ▼
[搜索结果页] /search_results/<session_id>/<keywords>/<page>
  │  展示：最多 10 个商品（每页），共最多 50 个结果
  │  动作：click[商品标题] / click[Next >] / click[< Prev]
  │
  ▼
[商品详情页] /item_page/<session_id>/<asin>/...
  │  展示：标题、价格、选项（颜色/尺码）、图片
  │  动作：click[Description] / click[Features] / click[Reviews]
  │        click[颜色选项] / click[尺码选项]
  │        click[Buy Now]  ← 触发奖励计算
  │
  ├──▶ [子页面] /item_sub_page/...
  │     展示：描述/特性/评论/属性详情
  │     动作：click[Back to Search]
  │
  ▼
[完成页] /done/<session_id>/<asin>/<options>
     展示：奖励分数、购买详情、MTurk 验证码
```

## 二、Session 管理机制

```python
# session_id 有两种模式：
# 1. 固定目标：session_id = "fixed_42"  → 使用 goals[42]
# 2. 随机目标：session_id = "ABC"       → 按权重随机抽取 goal

user_sessions[session_id] = {
    'goal': goal,   # 包含 instruction_text, attributes, goal_options, price_upper
    'done': False,
    'reward': ...   # 购买后填入
}
```

## 三、搜索流程详解

```
用户输入关键词
      │
      ▼
get_top_n_product_from_keywords()
      │
      ├── 关键词以 <r> 开头 → 随机返回 50 个商品
      ├── 关键词以 <a> 开头 → 按属性过滤
      ├── 关键词以 <c> 开头 → 按类别过滤
      ├── 关键词以 <q> 开头 → 按原始查询词过滤
      └── 普通关键词 → Lucene 搜索，返回 top-50
                │
                ▼
         get_product_per_page()
         每页展示 10 个（PRODUCT_WINDOW=10）
```

## 四、动作空间

| 动作 | 格式 | 说明 |
|------|------|------|
| 搜索 | `search[关键词]` | 触发 Lucene 搜索 |
| 点击商品 | `click[商品标题]` | 进入商品详情页 |
| 点击选项 | `click[red]` / `click[size 10]` | 选择颜色/尺码 |
| 翻页 | `click[Next >]` / `click[< Prev]` | 搜索结果翻页 |
| 查看子页 | `click[Description]` 等 | 查看详情/特性/评论 |
| 返回 | `click[Back to Search]` | 返回搜索结果 |
| 购买 | `click[Buy Now]` | 完成购买，触发奖励 |

## 五、轨迹日志

每个 session 生成一个 `.jsonl` 文件，每行一个 JSON：

```json
{"page": "index",          "url": "...", "goal": {...}}
{"page": "search_results", "url": "...", "content": {"keywords": [...], "search_result_asins": [...]}}
{"page": "item_page",      "url": "...", "content": {"asin": "B08...", "options": {}}}
{"page": "done",           "url": "...", "reward": 0.75, "reward_info": {...}}
```

日志路径：`user_session_logs/mturk/<session_id>.jsonl`
