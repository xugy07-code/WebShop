# 简化后的核心代码

> 这里给出简化后的关键文件完整实现，可直接替换原始文件。
> 每个文件都标注了原始行数 → 简化后行数。

---

## 1. `web_agent_site/config.py`（新增，~40 行）

```python
# web_agent_site/config.py
from pathlib import Path
from dataclasses import dataclass, field

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / 'data'
SEARCH_ENGINE_DIR = BASE_DIR.parent / 'search_engine'


@dataclass
class WebShopConfig:
    # 数据文件（默认 1000 商品小数据集）
    products_path: Path = DATA_DIR / 'items_shuffle_1000.json'
    attrs_path: Path = DATA_DIR / 'items_ins_v2_1000.json'
    human_ins_path: Path = DATA_DIR / 'items_human_ins.json'

    # 搜索参数
    search_return_n: int = 50
    product_window: int = 10

    # 服务器
    host: str = '0.0.0.0'
    port: int = 3000
    log_dir: Path = BASE_DIR.parent / 'user_session_logs' / 'mturk'


# 全局配置实例
config = WebShopConfig()
```

---

## 2. `web_agent_site/engine/loader.py`（新增，~100 行）

> 从 `engine.py` 的 `load_products()` 拆出，职责单一。

```python
# web_agent_site/engine/loader.py
import json
import random
import re
from collections import defaultdict
from decimal import Decimal
from tqdm import tqdm
from web_agent_site.config import config

_KEYS_TO_REMOVE = [
    'product_information', 'brand', 'brand_url', 'list_price',
    'availability_quantity', 'availability_status', 'total_reviews',
    'total_answered_questions', 'seller_id', 'seller_name',
    'fulfilled_by_amazon', 'fast_track_message', 'aplus_present',
    'small_description_old',
]


def _parse_pricing(pricing_str: str) -> list[float]:
    if not pricing_str:
        return [100.0]
    prices = [
        float(Decimal(re.sub(r'[^\d.]', '', p)))
        for p in pricing_str.split('$')[1:]
    ]
    return prices[:2] if prices else [100.0]


def _parse_options(customization_options: dict) -> tuple[dict, dict]:
    options, option_to_image = {}, {}
    for name, contents in (customization_options or {}).items():
        if not contents:
            continue
        values = []
        for item in contents:
            val = item['value'].strip().replace('/', ' | ').lower()
            values.append(val)
            option_to_image[val] = item.get('image')
        options[name.lower()] = values
    return options, option_to_image


def _build_product(raw: dict, attributes: dict, human_attrs: dict) -> dict | None:
    asin = raw.get('asin', '')
    if not asin or asin == 'nan' or len(asin) > 10:
        return None

    pricing = _parse_pricing(raw.get('pricing', ''))
    price_tag = f"${pricing[0]}" if len(pricing) == 1 else f"${pricing[0]} to ${pricing[1]}"
    options, option_to_image = _parse_options(raw.get('customization_options'))

    return {
        'asin': asin,
        'Title': raw['name'],
        'Description': raw.get('full_description', ''),
        'BulletPoints': raw['small_description'] if isinstance(raw.get('small_description'), list) else [raw.get('small_description', '')],
        'Price': price_tag,
        'pricing': pricing,
        'options': options,
        'option_to_image': option_to_image,
        'Attributes': attributes.get(asin, {}).get('attributes', ['DUMMY_ATTR']),
        'instructions': human_attrs.get(asin, []),
        'MainImage': raw['images'][0] if raw.get('images') else '',
        'category': raw.get('category', ''),
        'query': raw.get('query', '').lower().strip(),
        'product_category': raw.get('product_category', ''),
        'name': raw['name'],
    }


def load_products(
    filepath: str | None = None,
    num_products: int | None = None,
) -> tuple[list, dict, dict, dict]:
    filepath = filepath or str(config.products_path)

    with open(filepath) as f:
        raw_list = json.load(f)
    if num_products:
        raw_list = raw_list[:num_products]

    # 删除无用字段
    for p in raw_list:
        for k in _KEYS_TO_REMOVE:
            p.pop(k, None)

    with open(config.attrs_path) as f:
        attributes = json.load(f)
    with open(config.human_ins_path) as f:
        human_attrs = json.load(f)

    all_products, seen = [], set()
    attribute_to_asins = defaultdict(set)

    for raw in tqdm(raw_list, desc='Loading products'):
        product = _build_product(raw, attributes, human_attrs)
        if product is None or product['asin'] in seen:
            continue
        seen.add(product['asin'])
        all_products.append(product)
        for attr in product['Attributes']:
            attribute_to_asins[attr].add(product['asin'])

    product_item_dict = {p['asin']: p for p in all_products}
    product_prices = {
        p['asin']: (random.uniform(*p['pricing'][:2]) if len(p['pricing']) > 1 else p['pricing'][0])
        for p in all_products
    }
    return all_products, product_item_dict, product_prices, attribute_to_asins
```

---

## 3. `baseline_models/agent.py`（162 → 80 行）

```python
# baseline_models/agent.py
import os
import random
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from models.bert import BertConfigForWebshop, BertModelForWebshop

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class State:
    obs: list[int]
    goal: list[int]
    click: bool
    estimate: float
    image_feat: Optional[torch.Tensor] = None


class Agent:
    def __init__(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(
            'bert-base-uncased', truncation_side='left', max_length=512
        )
        self.tokenizer.add_tokens(
            ['[button]', '[button_]', '[clicked button]', '[clicked button_]'],
            special_tokens=True
        )
        config = BertConfigForWebshop(image=args.get_image, pretrained_bert=(args.bert_path != 'scratch'))
        self.network = BertModelForWebshop(config)
        if args.bert_path and args.bert_path != 'scratch':
            self.network.load_state_dict(
                torch.load(args.bert_path, map_location='cpu'), strict=False
            )
        self.network = self.network.to(device)

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=args.learning_rate)
        self.gamma = args.gamma
        self.clip = args.clip
        self.w = {'loss_pg': args.w_pg, 'loss_td': args.w_td, 'loss_il': args.w_il, 'loss_en': args.w_en}
        self.save_path = args.output_dir

    def encode(self, text: str, max_length: int = 512) -> list[int]:
        text = text.lower().replace('"', '').replace("'", "").strip().replace('[sep]', '[SEP]')
        return self.tokenizer.encode(text, truncation=True, max_length=max_length)

    def build_state(self, ob: str, info: dict) -> State:
        return State(
            obs=self.encode(ob),
            goal=self.encode(info['goal']),
            click=info['valid'][0].startswith('click['),
            estimate=info['estimate_score'],
            image_feat=info.get('image_feat'),
        )

    def act(self, states, valid_acts, method='softmax', eps=0.1):
        act_ids = [[self.encode(a, 64) for a in acts] for acts in valid_acts]
        act_values, act_sizes, values = self.network.rl_forward(states, act_ids, value=True, act=True)
        act_values = act_values.split(act_sizes)

        if method == 'softmax':
            act_idxs = [torch.multinomial(F.softmax(v, dim=0), 1).item() for v in act_values]
        elif method == 'greedy':
            act_idxs = [v.argmax().item() for v in act_values]
        else:  # eps-greedy
            act_idxs = [v.argmax().item() if random.random() > eps else random.randrange(len(v)) for v in act_values]

        act_strs = [acts[idx] for acts, idx in zip(valid_acts, act_idxs)]
        return act_strs, [act_ids[i][idx] for i, idx in enumerate(act_idxs)], values

    def update(self, transitions, last_values):
        returns, advs = [], []
        R = last_values.detach()
        for t in reversed(transitions):
            R = torch.FloatTensor(t.reward).to(device) + self.gamma * R * (1 - torch.FloatTensor(t.done).to(device))
            advs.insert(0, R - t.value)
            returns.insert(0, R)

        total_loss = torch.tensor(0.0, device=device)
        for t, adv in zip(transitions, advs):
            log_valid, sizes = self.network.rl_forward(t.state, t.valid_acts)
            log_a = torch.stack([lv[va.index(a)] for lv, va, a in zip(log_valid.split(sizes), t.valid_acts, t.act)])
            loss = (self.w['loss_pg'] * -(log_a * adv.detach()).mean()
                  + self.w['loss_td'] * adv.pow(2).mean()
                  + self.w['loss_en'] * (log_valid * log_valid.exp()).mean())
            total_loss = total_loss + loss / len(transitions)

        total_loss.backward()
        nn.utils.clip_grad_norm_(self.network.parameters(), self.clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        return {'loss': total_loss.item()}

    def save(self):
        torch.save(self.network, os.path.join(self.save_path, 'model.pt'))

    def load(self):
        self.network = torch.load(os.path.join(self.save_path, 'model.pt'))
```

---

## 4. 简化后的 `train_choice_il.py`（629 → ~150 行）

```python
# baseline_models/train_choice_il_simple.py
import json, random, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_scheduler
from datasets import Dataset
from models.bert import BertModelForWebshop, BertConfigForWebshop

# ── 配置 ──────────────────────────────────────────────────────────
TRAJ_PATH   = "./data/il_trajs_finalized_images.jsonl"
GOALS_PATH  = "./data/human_goals.json"
CKPT_DIR    = "./ckpts/web_click"
EPOCHS      = 10
BATCH_SIZE  = 64
LR          = 1e-5
MAX_STATE   = 512
MAX_ACTION  = 128

tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', truncation_side='left')
tokenizer.add_tokens(['[button]', '[button_]', '[clicked button]', '[clicked button_]'], special_tokens=True)

# ── 数据 ──────────────────────────────────────────────────────────
def load_data(split: str) -> Dataset:
    human_goals = json.load(open(GOALS_PATH))
    split_range = {'train': range(1500, len(human_goals)), 'eval': range(500, 1500), 'test': range(0, 500)}[split]

    states, actions, labels, sizes, images = [], [], [], [], []
    with open(TRAJ_PATH) as f:
        trajs = [json.loads(l) for l in f]
    random.seed(233); random.shuffle(trajs)

    for traj in trajs:
        goal = traj['states'][0].lower().replace('"','').replace("'",'')
        goal = goal.replace('amazon shopping game\ninstruction:','').replace('webshop\ninstruction:','').strip()
        if goal not in human_goals or human_goals.index(goal) not in split_range:
            continue
        imgs = traj.get('images', [0] * len(traj['states']))
        for state, acts, idx, img in zip(traj['states'], traj['available_actions'], traj['action_idxs'], imgs):
            if idx == -1: continue
            if len(acts) > 20:
                keep = list(range(6)) + random.sample(range(6, len(acts)), 10)
                if idx not in keep: keep.append(idx)
                keep.sort(); acts = [acts[i] for i in keep]; idx = keep.index(idx)
            states.append(state.lower().strip())
            actions.extend(a.lower().strip() for a in acts)
            labels.append(idx); sizes.append(len(acts))
            images.append([0.]*512 if img == 0 else img)

    s_enc = tokenizer(states, padding='max_length', max_length=MAX_STATE, truncation=True, return_tensors='pt')
    a_enc = tokenizer(actions, padding='max_length', max_length=MAX_ACTION, truncation=True, return_tensors='pt')
    return Dataset.from_dict({
        'state_input_ids':       s_enc['input_ids'],
        'state_attention_mask':  s_enc['attention_mask'],
        'action_input_ids':      a_enc['input_ids'].split(sizes),
        'action_attention_mask': a_enc['attention_mask'].split(sizes),
        'sizes': sizes, 'labels': labels,
        'images': torch.tensor(images),
    })


def collate(batch):
    s_ids, s_mask, a_ids, a_mask, sizes, labels, images = [], [], [], [], [], [], []
    for b in batch:
        s_ids.append(b['state_input_ids']); s_mask.append(b['state_attention_mask'])
        a_ids.extend(b['action_input_ids']); a_mask.extend(b['action_attention_mask'])
        sizes.append(b['sizes']); labels.append(b['labels']); images.append(b['images'])
    return {
        'state_input_ids':      torch.stack(s_ids),
        'state_attention_mask': torch.stack(s_mask),
        'action_input_ids':     torch.stack(a_ids),
        'action_attention_mask':torch.stack(a_mask),
        'sizes':  torch.tensor(sizes),
        'labels': torch.tensor(labels),
        'images': torch.stack(images),
    }


# ── 训练 ──────────────────────────────────────────────────────────
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BertModelForWebshop(BertConfigForWebshop(image=True)).to(device)

    train_dl = DataLoader(load_data('train'), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    scheduler = get_scheduler('linear', optimizer, num_warmup_steps=100, num_training_steps=EPOCHS*len(train_dl))

    for epoch in range(EPOCHS):
        model.train(); total_loss = 0
        for batch in train_dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward(); optimizer.step(); scheduler.step(); optimizer.zero_grad()
            total_loss += loss.item()
        print(f"Epoch {epoch}: loss={total_loss/len(train_dl):.4f}")
        torch.save(model.state_dict(), f"{CKPT_DIR}/epoch_{epoch}/model.pth")


if __name__ == '__main__':
    train()
```

---

## 简化效果对比

| 文件 | 原始行数 | 简化后 | 减少 |
|------|---------|--------|------|
| `engine.py` (load部分) | 130 行 | 拆为 loader.py ~100 行 | 逻辑更清晰 |
| `app.py` | 280 行 | ~120 行 | **-57%** |
| `agent.py` | 162 行 | ~80 行 | **-51%** |
| `train_choice_il.py` | 629 行 | ~150 行 | **-76%** |
| `models/rnn.py` | 121 行 | 删除 | **-100%** |
| **合计** | **~1322 行** | **~450 行** | **-66%** |
