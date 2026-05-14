# 奖励机制详解

## 奖励公式

```
total_reward = (num_attr_matches + num_option_matches + r_price)
               ─────────────────────────────────────────────────  × r_type
               (len(attributes) + len(goal_options) + 1)
```

奖励值范围：**0.0 ~ 1.0**

## 四个子奖励

### 1. 类型奖励 `r_type`（乘法因子）

判断购买的商品是否与目标商品**同类**：

| 条件 | r_type |
|------|--------|
| query 完全匹配 OR 类别匹配 OR 标题相似度 > 0.2 | 1.0 |
| 标题相似度 < 0.1 | 0.1 |
| 标题相似度 = 0.0（完全不相关） | 0.0 |

标题相似度 = 名词交集 / 目标名词数（用 spaCy 提取 NOUN/PROPN）

### 2. 属性奖励 `r_attr`

目标属性（如 "waterproof", "leather"）在购买商品中的匹配比例：

```python
# 匹配策略（按优先级）：
# 1. 与商品 Attributes 列表做模糊匹配（fuzz.token_set_ratio > 85）
# 2. 在 Title / BulletPoints / Description 中做字符串包含检查
r_attr = num_attr_matches / len(goal_attrs)
```

### 3. 选项奖励 `r_option`

购买时选择的规格（颜色/尺码）与目标规格的匹配比例：

```python
# 先做颜色标准化（normalize_color），再模糊匹配
r_option = num_option_matches / len(goal_options)
```

### 4. 价格奖励 `r_price`

```python
r_price = 1 if price <= goal['price_upper'] else 0
```

## 奖励计算示例

**目标**：买一双黑色运动鞋，尺码 10，价格低于 80 美元
- `attributes = ["running", "breathable"]`
- `goal_options = {"color": "black", "size": "10"}`
- `price_upper = 80.0`

**购买结果**：黑色运动鞋，尺码 10，价格 65 美元，有 "running" 属性

```
num_attr_matches = 1  (只匹配到 "running")
num_option_matches = 2  (black ✓, size 10 ✓)
r_price = 1  (65 < 80 ✓)
r_type = 1.0  (同类商品)

total = (1 + 2 + 1) / (2 + 2 + 1) × 1.0 = 4/5 = 0.8
```

## 目标生成

### 人工目标（默认）
来自 `items_human_ins.json`，由 MTurk 工人标注，更自然：
```json
{
  "instruction": "I need a pair of running shoes for men",
  "instruction_attributes": ["running", "men"],
  "instruction_options": {"color": "black", "size": "10"}
}
```

### 合成目标
从商品属性自动生成，覆盖所有选项组合（颜色×尺码的笛卡尔积）。

### 目标权重
合成目标按属性稀有度加权，避免常见属性主导训练：
```python
goal['weight'] = sum(1/cnt_atts[att] for att in attributes) / len(attributes)
```
