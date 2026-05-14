# 训练体系总览

## 一句话回答

WebShop **既有训练，也可以用大模型**。两条路并行：

| 路线 | 说明 | 效果 |
|------|------|------|
| **传统训练**（IL + RL） | 从头训练 BERT/BART/RNN，需要 GPU + 数据 | 论文最优解 |
| **大模型直接用**（LLM Agent） | GPT/Claude 直接读页面文本，输出动作 | 无需训练，工程更简单 |

---

## 训练路线全景

```
数据来源
  ├── 人工轨迹（MTurk 工人操作记录）→ 模仿学习 IL
  └── 环境交互（Agent 自己探索）    → 强化学习 RL

                    ┌─────────────────────────────────┐
                    │         两个子任务               │
                    │                                 │
                    │  搜索子任务          选择子任务   │
                    │  "搜什么关键词"      "点哪个按钮" │
                    │                                 │
                    │  BART (seq2seq)    BERT (分类)   │
                    │  Search IL         Choice IL     │
                    │                                 │
                    │         RL 联合训练              │
                    │    BERT/RNN + PPO-style          │
                    └─────────────────────────────────┘
```

---

## 三种训练模式

### 模式 1：Search IL（搜索模仿学习）

**目标**：给定购物指令，生成最优搜索关键词

**模型**：`facebook/bart-large`（seq2seq 生成模型）

**数据**：`data/goal_query_map.json`
```json
{
  "find me a pair of running shoes for men": [
    "men running shoes",
    "athletic shoes men",
    "running sneakers male"
  ]
}
```

**训练**：
```bash
cd baseline_models
python train_search_il.py
# 输出到 ./ckpts/web_search/checkpoint-800/
```

**推理**：
```python
query = bart_predict(instruction, bart_model, num_beams=5, num_return_sequences=5)
# 返回 top-5 候选搜索词，取第一个效果最好
```

---

### 模式 2：Choice IL（选择模仿学习）

**目标**：给定当前页面状态 + 所有可点击元素，选择正确的动作

**模型**：`bert-base-uncased`（微调为多选分类）

**数据**：`data/il_trajs_finalized_images.jsonl`
每行一条轨迹：
```json
{
  "states": ["页面文本1", "页面文本2", ...],
  "available_actions": [["click[item1]", "click[item2]"], ...],
  "action_idxs": [2, 0, ...],
  "images": [[0.1, 0.2, ...], ...]
}
```

**模型结构**（`BertModelForWebshop`）：
```
状态文本 → BERT → state_rep (768)
动作文本 → BERT → action_rep (768)
                    ↓
              BiAttention（双向注意力）
                    ↓
              Linear(768×4 → 768) → ReLU
                    ↓
              Linear(768 → 1) → 每个动作的得分
                    ↓
              log_softmax → 选概率最高的动作
```

**训练**：
```bash
python train_choice_il.py
# 输出到 ./ckpts/web_click/epoch_9/model.pth
```

---

### 模式 3：RL（强化学习）

**目标**：端到端优化，最大化购买奖励

**算法**：类 PPO（Actor-Critic，Policy Gradient）

**损失函数**（四项加权）：
```python
loss = w_pg * loss_pg   # Policy Gradient 损失（主要）
     + w_td * loss_td   # TD 误差（Critic 损失）
     + w_il * loss_il   # 模仿学习正则（可选）
     + w_en * loss_en   # 熵正则（鼓励探索）
```

**训练循环**：
```
初始化 4 个并行环境
    │
    ▼
每步：Agent.act() → 4 个动作（softmax 采样）
    │
    ▼
4 个环境各执行动作 → 得到 (obs, reward, done)
    │
    ▼
积累 8 步轨迹（bptt=8）
    │
    ▼
Agent.update() → 计算 returns + advantages → 反向传播
    │
    ▼
每 500 步评估一次，每 5000 步测试一次
```

**训练**：
```bash
python train_rl.py \
  --network bert \
  --bert_path ./ckpts/web_click/epoch_9/model.pth \  # 用 IL 预训练权重初始化
  --num_envs 4 \
  --max_steps 300000
```

---

## 数据集划分

| 划分 | 目标索引范围 | 用途 |
|------|------------|------|
| test | 0 ~ 499 | 最终测试（500 条） |
| eval | 500 ~ 1499 | 验证集（1000 条） |
| train | 1500 ~ end | 训练集 |

---

## 各模型效果对比（论文数据）

| 模型 | 平均奖励 | 说明 |
|------|---------|------|
| Random | 0.10 | 随机点击 |
| Rule-based | 0.40 | 规则匹配 |
| Search IL | 0.43 | 只优化搜索 |
| Choice IL | 0.59 | 只优化选择 |
| IL + RL | **0.62** | 最优 |
| Human | 0.59 | 人类基准 |

> IL 预训练 + RL 微调是最优策略。纯 RL 从零训练效果差。
