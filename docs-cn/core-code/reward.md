# 核心代码解析：奖励系统

## 奖励计算入口

**位置**：`web_agent_site/engine/goal.py`

```python
def get_reward(purchased_product, goal, price, options, **kwargs):
    """
    purchased_product: 购买的商品对象
    goal: 目标对象（包含 instruction_text, attributes, goal_options, price_upper）
    price: 实际购买价格
    options: 用户选择的规格 {'color': 'black', 'size': '10'}
    """
    
    # 1. 类型奖励（乘法因子）
    r_type_dict = get_type_reward(purchased_product, goal)
    
    # 2. 价格奖励（0 或 1）
    r_price = (price <= goal['price_upper'])
    
    # 3. 属性奖励（0~1）
    r_att, num_attr_matches = get_attribute_reward(purchased_product, goal)
    
    # 4. 选项奖励（0~1）
    r_option, num_option_matches = get_option_reward(
        list(options.values()),
        goal['goal_options'].items()
    )
    
    # 5. 综合计算
    total_reward = (
        (num_attr_matches + num_option_matches + r_price)
        / (len(goal['attributes']) + len(goal['goal_options']) + 1)
    ) * r_type_dict['r_type']
    
    return total_reward
```

## 属性匹配逻辑

```python
def get_attribute_reward(purchased_product, goal):
    for g_attr in goal_attrs:
        # 策略1：与商品 Attributes 列表模糊匹配
        for p_attr in purchased_attrs:
            if fuzz.token_set_ratio(p_attr, g_attr) > 85:
                matched = True; break
        
        # 策略2：在文本字段中查找
        if not matched:
            if (g_attr in product['Title'].lower() or
                g_attr in ' '.join(product['BulletPoints']).lower() or
                g_attr in product['Description'].lower()):
                matched = True
```

## 颜色标准化

```python
# normalize.py 将颜色别名统一
# 例如：'navy' → 'blue', 'scarlet' → 'red'
# 用于选项匹配，避免因颜色名称不同导致误判
purchased_options = [normalize_color(o) for o in purchased_options]
goal_options = [normalize_color(o) for o in goal_options]
```

## 目标权重（合成目标）

```python
# 稀有属性的目标权重更高，避免训练偏向常见属性
goal['weight'] = sum(1/cnt_atts[att] for att in attributes) / len(attributes)

# 人工目标权重统一为 1
goal['weight'] = 1
```
