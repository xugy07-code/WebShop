# 核心代码解析：引擎层

## 1. 商品加载 `load_products()`

**位置**：`web_agent_site/engine/engine.py`

```python
def load_products(filepath, num_products=None, human_goals=True):
    # 1. 读取商品 JSON（items_shuffle_1000.json 或 items_shuffle.json）
    with open(filepath) as f:
        products = json.load(f)
    
    # 2. 清理无用字段（brand_url, seller_id 等 15 个字段）
    products = clean_product_keys(products)
    
    # 3. 读取属性文件（items_ins_v2_1000.json）
    with open(DEFAULT_ATTR_PATH) as f:
        attributes = json.load(f)
    
    # 4. 读取人工指令（items_human_ins.json）
    with open(HUMAN_ATTR_PATH) as f:
        human_attributes = json.load(f)
    
    # 5. 构建标准化商品对象
    for p in products:
        p['Title'] = p['name']
        p['Description'] = p['full_description']
        p['BulletPoints'] = p['small_description']  # 商品卖点列表
        p['options'] = {...}  # 颜色/尺码等选项
        p['Attributes'] = attributes[asin]['attributes']  # 商品属性标签
        p['instructions'] = human_attributes[asin]  # 人工购物指令
    
    # 6. 返回四个数据结构
    return all_products, product_item_dict, product_prices, attribute_to_asins
    #      列表           asin→商品字典      asin→价格字典   属性→asin集合
```

**关键数据结构**：
```python
product = {
    'asin': 'B08XYZ123',          # 商品唯一 ID（Amazon ASIN 格式）
    'Title': '...',                # 商品标题
    'Description': '...',          # 完整描述
    'BulletPoints': ['...', '...'],# 卖点列表
    'Price': '$29.99',             # 展示价格
    'pricing': [29.99],            # 数值价格（用于奖励计算）
    'options': {                   # 可选规格
        'color': ['red', 'blue'],
        'size': ['s', 'm', 'l']
    },
    'Attributes': ['waterproof', 'lightweight'],  # 属性标签
    'MainImage': 'https://...',    # 主图 URL
    'category': 'Sports',
    'query': 'running shoes',      # 原始搜索词
    'product_category': 'Sports › Shoes › Running',
}
```

## 2. 搜索 `get_top_n_product_from_keywords()`

```python
def get_top_n_product_from_keywords(keywords, search_engine, ...):
    if keywords[0] == '<r>':
        # 随机模式
        return random.sample(all_products, k=50)
    elif keywords[0] == '<a>':
        # 属性过滤模式
        attribute = ' '.join(keywords[1:])
        asins = attribute_to_asins[attribute]
        return [p for p in all_products if p['asin'] in asins]
    else:
        # 正常 Lucene 搜索
        keywords = ' '.join(keywords)
        hits = search_engine.search(keywords, k=50)
        top_n_asins = [json.loads(search_engine.doc(h.docid).raw())['id'] for h in hits]
        return [product_item_dict[asin] for asin in top_n_asins if asin in product_item_dict]
```

## 3. HTML 渲染 `map_action_to_html()`

动作 → HTML 模板的映射：

```python
ACTION_TO_TEMPLATE = {
    'Description': 'description_page.html',
    'Features':    'features_page.html',
    'Reviews':     'review_page.html',
    'Attributes':  'attributes_page.html',
}

def map_action_to_html(action, **kwargs):
    action_name, action_arg = parse_action(action)
    # action 格式：'start' / 'search' / 'click[Buy Now]' / 'click[Description]'
    # 根据 action 选择对应模板，用 render_template_string 渲染
```

## 4. 动作解析 `parse_action()`

```python
def parse_action(action):
    # 正则：(.+)\[(.+)\]
    # 'click[Buy Now]' → ('click', 'Buy Now')
    # 'search'         → ('search', None)
    # 'start'          → ('start', None)
```

## 5. 价格生成 `generate_product_prices()`

```python
def generate_product_prices(all_products):
    for product in all_products:
        pricing = product['pricing']
        if not pricing:
            price = 100.0          # 无价格信息默认 $100
        elif len(pricing) == 1:
            price = pricing[0]     # 固定价格
        else:
            price = random.uniform(*pricing[:2])  # 区间价格随机取
```

> **注意**：价格在每次 `load_products()` 时随机生成，不固定。这是设计上的随机性，用于增加训练多样性。
