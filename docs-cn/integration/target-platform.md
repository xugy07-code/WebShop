# WebShop 整合到 Target 平台 / 多电商平台方案

## 核心价值判断

WebShop 对 Target 平台的价值不在于直接部署，而在于：

| 价值 | 说明 |
|------|------|
| **训练数据生成器** | 用 WebShop 仿真环境大规模生成 Agent 训练数据 |
| **Agent 评估基准** | 在受控环境中评估购物 Agent 的能力 |
| **奖励函数参考** | 借鉴其奖励设计用于 Target 自己的 Agent 训练 |
| **迁移学习起点** | 在 WebShop 预训练，迁移到 Target.com |

---

## 方案一：Agent 迁移（推荐，最直接）

### 思路
复用 WebShop 的 `transfer/` 模块，将训练好的 Agent 迁移到 Target.com。

### 需要实现的接口

参考 `transfer/predict_help.py` 中 Amazon 的实现，为 Target 实现两个函数：

```python
# 1. 解析搜索结果页
def parse_results_target(page_source: str, query: str) -> list[dict]:
    """
    输入：Target.com 搜索结果页的 HTML
    输出：商品列表
    [
        {
            'asin': 'target_item_id',
            'Title': '商品标题',
            'Price': '$29.99',
            'URL': 'https://www.target.com/p/...',
        },
        ...
    ]
    """
    soup = BeautifulSoup(page_source, 'html.parser')
    # 解析 Target.com 的商品卡片 HTML 结构
    ...

# 2. 解析商品详情页
def parse_item_page_target(page_source: str) -> dict:
    """
    输入：Target.com 商品详情页的 HTML
    输出：商品详情
    {
        'Title': '...',
        'Description': '...',
        'BulletPoints': ['...'],
        'options': {'color': [...], 'size': [...]},
        'Price': '$29.99',
    }
    """
    ...
```

### 接入 run_episode

在 `transfer/app.py` 的 `run_episode()` 中添加 Target 分支：

```python
def run_episode(query, platform='target'):
    if platform == 'target':
        # 用 Selenium 或 requests 抓取 Target.com
        results_html = fetch_target_search(query)
        products = parse_results_target(results_html, query)
    elif platform == 'amazon':
        ...
```

---

## 方案二：WebShop 作为 Target 购物 Agent 的训练环境

### 思路
用 WebShop 的 Gym 环境训练 Agent，然后在 Target.com 上评估。

### 数据替换

将 WebShop 的商品数据替换为 Target 商品数据：

```python
# 1. 从 Target API 获取商品数据
# Target 开放 API：https://developer.target.com/
# 需要申请 API Key

import requests

def fetch_target_products(category: str, limit: int = 1000) -> list:
    """从 Target Redsky API 获取商品"""
    url = "https://redsky.target.com/redsky_aggregations/v1/web/plp_search_v2"
    params = {
        'key': YOUR_API_KEY,
        'category': category,
        'count': limit,
        'default_purchasability_filter': True,
    }
    resp = requests.get(url, params=params)
    return resp.json()['data']['search']['products']

# 2. 转换为 WebShop 格式
def convert_target_to_webshop(target_product: dict) -> dict:
    return {
        'asin': target_product['tcin'],           # Target 商品 ID
        'name': target_product['item']['product_description']['title'],
        'full_description': target_product['item']['product_description']['downstream_description'],
        'small_description': target_product['item']['product_description']['bullet_descriptions'],
        'pricing': [target_product['price']['current_retail']],
        'images': [target_product['item']['enrichment']['images']['primary_image_url']],
        'category': target_product['item']['merchandise_classification']['class_description'],
        'customization_options': {},  # 从 Target API 解析颜色/尺码
    }
```

### 训练流程

```
Target 商品数据
      │
      ▼ convert_target_to_webshop()
WebShop 格式 JSON
      │
      ▼ setup.sh（重建索引）
WebShop 环境
      │
      ▼ 训练 IL/RL Agent
      │
      ▼ 在 Target.com 上评估（方案一的迁移接口）
```

---

## 方案三：整合到多电商平台（Target + Amazon + eBay）

### 统一商品接口设计

```python
# 定义统一的商品数据模型
from dataclasses import dataclass
from typing import Optional

@dataclass
class UnifiedProduct:
    platform: str           # 'target' | 'amazon' | 'ebay'
    product_id: str         # 平台内唯一 ID
    title: str
    description: str
    bullet_points: list[str]
    price: float
    price_range: Optional[tuple[float, float]]
    options: dict           # {'color': [...], 'size': [...]}
    attributes: list[str]   # 标准化属性标签
    category: str
    image_url: str
    url: str                # 商品页面 URL

# 各平台适配器
class TargetAdapter:
    def fetch_search(self, query: str) -> list[UnifiedProduct]: ...
    def fetch_product(self, product_id: str) -> UnifiedProduct: ...

class AmazonAdapter:
    def fetch_search(self, query: str) -> list[UnifiedProduct]: ...
    def fetch_product(self, product_id: str) -> UnifiedProduct: ...
```

### 统一 Gym 环境

```python
class MultiPlatformShoppingEnv(gym.Env):
    """
    支持多平台的购物 Gym 环境
    在 WebShop 的基础上扩展
    """
    def __init__(self, platforms=['target', 'amazon'], ...):
        self.adapters = {
            'target': TargetAdapter(),
            'amazon': AmazonAdapter(),
        }
    
    def step(self, action):
        # 动作空间与 WebShop 相同：search[...] / click[...]
        # 但底层调用对应平台的 API
        ...
    
    def get_reward(self, purchased_product, goal):
        # 复用 WebShop 的奖励函数
        from web_agent_site.engine.goal import get_reward
        return get_reward(purchased_product, goal, ...)
```

---

## 方案四：WebShop 奖励函数用于 Target 推荐系统

### 思路
将 WebShop 的奖励函数作为**用户满意度评估器**，用于评估推荐结果质量。

```python
from web_agent_site.engine.goal import get_reward, get_attribute_reward, get_option_reward

def evaluate_recommendation(recommended_product: dict, user_intent: dict) -> float:
    """
    评估推荐商品与用户意图的匹配度
    
    user_intent = {
        'attributes': ['waterproof', 'lightweight'],  # 从用户查询中提取
        'goal_options': {'color': 'black'},
        'price_upper': 80.0,
    }
    """
    reward, info = get_reward(
        purchased_product=recommended_product,
        goal=user_intent,
        price=recommended_product['price'],
        options=recommended_product.get('selected_options', {}),
        verbose=True
    )
    return reward
```

---

## 需要的工具和接口清单

### Target 平台接入

| 需要 | 说明 | 获取方式 |
|------|------|---------|
| Target API Key | 访问 Redsky API | https://developer.target.com/ |
| 商品搜索 API | 获取搜索结果 | Redsky `/plp_search_v2` |
| 商品详情 API | 获取商品详情 | Redsky `/pdp_client_v4_3` |
| 类别树 API | 获取商品分类 | Target Taxonomy API |
| 图像 CDN | 商品图片 | `target.scene7.com` |

### 技术工具

| 工具 | 用途 |
|------|------|
| `requests` / `httpx` | 调用 Target API |
| `BeautifulSoup4` | 解析 HTML（已在依赖中） |
| `Selenium` / `Playwright` | 浏览器自动化（已在依赖中） |
| `spaCy` | 从用户查询提取属性（已在依赖中） |
| `thefuzz` | 属性模糊匹配（已在依赖中） |

### 需要新开发的组件

```
1. TargetAdapter          - Target API 封装
2. ProductNormalizer      - 将 Target 商品格式转为 WebShop 格式
3. IntentExtractor        - 从自然语言查询提取 attributes/options
4. MultiPlatformEnv       - 统一多平台 Gym 环境
5. TransferEvaluator      - 在真实平台上评估 Agent 性能
```

---

## 快速验证路径（最小可行方案）

如果想快速验证可行性，建议按以下顺序：

```
第1步（1天）：
  用 WebShop 小数据集（1000商品）跑通 TextEnv
  验证 Agent 能达到 >0.5 的平均奖励

第2步（2天）：
  实现 parse_results_target() 和 parse_item_page_target()
  用 Selenium 抓取 Target.com 的搜索结果和商品页

第3步（1天）：
  在 transfer/app.py 中添加 Target 平台支持
  用已训练的 WebShop Agent 在 Target.com 上跑 10 个测试用例

第4步（评估）：
  人工评估 Agent 在 Target.com 上的购物成功率
  决定是否值得进一步投入
```

---

## 已知挑战

| 挑战 | 说明 | 应对 |
|------|------|------|
| Target.com 反爬 | 频繁请求会被封 | 使用官方 API，控制频率 |
| 商品属性不标准 | Target 商品属性格式各异 | 用 LLM 提取标准化属性 |
| 动态页面 | Target.com 大量 React 渲染 | 用 Playwright 等待渲染完成 |
| 价格实时变化 | 与 WebShop 静态价格不同 | 实时获取，不缓存 |
| 登录态 | 购买需要登录 | 仿真环境中模拟，不真实购买 |
