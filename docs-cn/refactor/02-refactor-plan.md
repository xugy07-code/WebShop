# 重构方案

## 重构原则

1. **保持接口不变**：Gym 环境接口（`reset/step/get_available_actions`）不变
2. **分步进行**：每步可独立测试，不一次性大改
3. **删多于改**：优先删除无用代码，而不是重写

---

## 第一步：清理死代码（30 分钟，零风险）

### 1.1 删除 engine.py 中注释掉的代码

```python
# 删除这些注释块（约 40 行）：
# with open(DEFAULT_REVIEW_PATH) as f:
#     reviews = json.load(f)
# all_reviews = dict()
# ...
# if asin in attributes and 'attributes' in attributes[asin]:
#     products[i]['Attributes'] = attributes[asin]['attributes']
# else:
#     products[i]['Attributes'] = ['DUMMY_ATTR']
```

### 1.2 删除 train_choice_il.py 无关代码

```python
# 删除：
# - 版权声明（15 行）
# - task_to_keys 字典（15 行）
# - require_version 调用
# - 未使用的 import（AutoModelForSequenceClassification 等）
```

### 1.3 删除 RNN 模型

```bash
rm baseline_models/models/rnn.py
# 同时删除 agent.py 中的 rnn 分支：
# if args.network == 'rnn': ...
```

---

## 第二步：拆分 load_products()（1 小时）

将 130 行的巨型函数拆为 4 个职责单一的函数：

```python
# 重构后的结构

def load_raw_products(filepath: str, num_products: int | None = None) -> list[dict]:
    """只负责读文件 + 清理字段"""
    with open(filepath) as f:
        products = json.load(f)
    products = _clean_product_keys(products)
    if num_products:
        products = products[:num_products]
    return products


def load_attributes(attr_path: str, human_path: str) -> tuple[dict, dict]:
    """只负责读属性文件"""
    with open(attr_path) as f:
        attributes = json.load(f)
    with open(human_path) as f:
        human_attributes = json.load(f)
    return attributes, human_attributes


def build_product(raw: dict, attributes: dict, human_attributes: dict) -> dict | None:
    """将单个原始商品转换为标准格式，失败返回 None"""
    asin = raw.get('asin', '')
    if asin == 'nan' or len(asin) > 10:
        return None
    
    return {
        'asin': asin,
        'Title': raw['name'],
        'Description': raw['full_description'],
        'BulletPoints': raw['small_description'] if isinstance(raw['small_description'], list) else [raw['small_description']],
        'Price': _format_price(raw.get('pricing', '')),
        'pricing': _parse_pricing(raw.get('pricing', '')),
        'options': _parse_options(raw.get('customization_options', {})),
        'Attributes': attributes.get(asin, {}).get('attributes', ['DUMMY_ATTR']),
        'instructions': human_attributes.get(asin, []),
        'MainImage': raw['images'][0] if raw.get('images') else '',
        'category': raw.get('category', ''),
        'query': raw.get('query', '').lower().strip(),
        'product_category': raw.get('product_category', ''),
    }


def load_products(filepath: str, num_products: int | None = None) -> tuple:
    """主入口：组合上面三个函数"""
    raw_products = load_raw_products(filepath, num_products)
    attributes, human_attributes = load_attributes(DEFAULT_ATTR_PATH, HUMAN_ATTR_PATH)
    
    all_products = []
    seen_asins = set()
    attribute_to_asins = defaultdict(set)
    
    for raw in tqdm(raw_products):
        product = build_product(raw, attributes, human_attributes)
        if product is None or product['asin'] in seen_asins:
            continue
        seen_asins.add(product['asin'])
        all_products.append(product)
        for attr in product['Attributes']:
            attribute_to_asins[attr].add(product['asin'])
    
    product_item_dict = {p['asin']: p for p in all_products}
    product_prices = _generate_prices(all_products)
    return all_products, product_item_dict, product_prices, attribute_to_asins
```

---

## 第三步：消除 app.py 全局变量（1 小时）

用单例类封装应用状态：

```python
# 重构前：8 个全局变量
search_engine = None
all_products = None
# ...

# 重构后：单例 AppState
from dataclasses import dataclass, field

@dataclass
class AppState:
    search_engine: object = None
    all_products: list = field(default_factory=list)
    product_item_dict: dict = field(default_factory=dict)
    product_prices: dict = field(default_factory=dict)
    attribute_to_asins: dict = field(default_factory=dict)
    goals: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    user_sessions: dict = field(default_factory=dict)
    user_log_dir: Path | None = None
    show_attrs: bool = False
    
    def is_initialized(self) -> bool:
        return self.search_engine is not None
    
    def initialize(self, num_products=None):
        if self.is_initialized():
            return
        self.all_products, self.product_item_dict, \
            self.product_prices, self.attribute_to_asins = load_products(
                DEFAULT_FILE_PATH, num_products
            )
        self.search_engine = init_search_engine(num_products)
        self.goals = get_goals(self.all_products, self.product_prices)
        random.seed(233)
        random.shuffle(self.goals)
        self.weights = [g['weight'] for g in self.goals]

state = AppState()  # 单例

# 路由中使用
@app.route('/<session_id>')
def index(session_id):
    state.initialize()
    # ...
```

---

## 第四步：简化 Agent（30 分钟）

```python
# 重构前：7 字段 namedtuple，有冗余
State = namedtuple('State', ('obs', 'goal', 'click', 'estimate', 'obs_str', 'goal_str', 'image_feat'))

# 重构后：dataclass，去掉冗余字段
@dataclass
class State:
    obs: list[int]          # token ids
    goal: list[int]         # token ids  
    click: bool             # 当前是否在点击页面
    estimate: float         # 当前估计分数
    image_feat: torch.Tensor | None = None
    
    # obs_str / goal_str 按需从 obs/goal decode，不存储
```

---

## 第五步：统一配置（30 分钟）

```python
# 新建 web_agent_site/config.py
from pathlib import Path
from dataclasses import dataclass

@dataclass
class WebShopConfig:
    # 数据路径
    data_dir: Path = Path(__file__).parent.parent / 'data'
    
    @property
    def products_1k(self) -> Path:
        return self.data_dir / 'items_shuffle_1000.json'
    
    @property
    def products_full(self) -> Path:
        return self.data_dir / 'items_shuffle.json'
    
    @property
    def attrs_1k(self) -> Path:
        return self.data_dir / 'items_ins_v2_1000.json'
    
    @property
    def attrs_full(self) -> Path:
        return self.data_dir / 'items_ins_v2.json'
    
    @property
    def human_instructions(self) -> Path:
        return self.data_dir / 'items_human_ins.json'
    
    # 搜索参数
    search_return_n: int = 50
    product_window: int = 10
    
    # 服务器
    host: str = '0.0.0.0'
    port: int = 3000

config = WebShopConfig()  # 全局配置单例
```

---

## 重构后的文件结构

```
web_agent_site/
├── config.py          # ← 新增：统一配置
├── app.py             # 280 → ~120 行
├── engine/
│   ├── engine.py      # 362 → ~200 行（拆分函数）
│   ├── loader.py      # ← 新增：商品加载逻辑
│   ├── goal.py        # 基本不变
│   └── normalize.py   # 基本不变
├── envs/
│   ├── web_agent_text_env.py   # 基本不变
│   └── web_agent_site_env.py   # 基本不变
└── utils.py           # 简化，路径移到 config.py

baseline_models/
├── agent.py           # 162 → ~80 行
├── env.py             # 238 → ~120 行
├── train_choice_il.py # 629 → ~150 行
├── train_search_il.py # 基本不变
├── train_rl.py        # 基本不变
└── models/
    └── bert.py        # 基本不变（删除 rnn.py）
```

---

## 重构验证步骤

每步重构后运行：

```bash
# 1. 单元测试
pytest -v

# 2. 快速冒烟测试
python -c "
from web_agent_site.envs import WebAgentTextEnv
import gym
env = gym.make('WebAgentTextEnv-v0', num_products=100)
obs, info = env.reset()
obs, r, done, info = env.step('search[shoes]')
print('OK:', obs[:50])
"

# 3. 奖励函数测试
pytest tests/web-agent-site/ -v
```
