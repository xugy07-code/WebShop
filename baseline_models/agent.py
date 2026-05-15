import os
import random
from dataclasses import dataclass
from typing import Optional, List
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from models.bert import BertConfigForWebshop, BertModelForWebshop

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class State:
    """Observation + goal encoding for one environment step."""
    obs: List[int]           # token ids for observation
    goal: List[int]          # token ids for goal
    click: bool              # True if valid actions start with click[
    estimate: float          # estimated score from env
    obs_str: str             # raw observation string (SEP-joined)
    goal_str: str            # raw goal string
    image_feat: Optional[object] = None  # 512-d image feature or None


from collections import namedtuple
TransitionPG = namedtuple('TransitionPG', ('state', 'act', 'reward', 'value', 'valid_acts', 'done'))


def discount_reward(transitions, last_values, gamma):
    returns, advantages = [], []
    R = last_values.detach()
    for t in reversed(range(len(transitions))):
        _, _, rewards, values, _, dones = transitions[t]
        R = torch.FloatTensor(rewards).to(device) + gamma * R * (1 - torch.FloatTensor(dones).to(device))
        adv = R - values
        returns.append(R)
        advantages.append(adv)
    return returns[::-1], advantages[::-1]


class Agent:
    def __init__(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(
            'bert-base-uncased', truncation_side='left', max_length=512)
        self.tokenizer.add_tokens(
            ['[button]', '[button_]', '[clicked button]', '[clicked button_]'],
            special_tokens=True,
        )

        if args.network == 'bert':
            config = BertConfigForWebshop(image=args.get_image, pretrained_bert=(args.bert_path != 'scratch'))
            self.network = BertModelForWebshop(config)
            if args.bert_path not in ('', 'scratch'):
                self.network.load_state_dict(
                    torch.load(args.bert_path, map_location='cpu'), strict=False)
        else:
            raise ValueError(f'Unknown network: {args.network}')

        self.network = self.network.to(device)
        self.save_path = args.output_dir
        self.clip = args.clip
        self.w = {'loss_pg': args.w_pg, 'loss_td': args.w_td, 'loss_il': args.w_il, 'loss_en': args.w_en}
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=args.learning_rate)
        self.gamma = args.gamma

    def build_state(self, ob, info) -> State:
        return State(
            obs=self.encode(ob),
            goal=self.encode(info['goal']),
            click=info['valid'][0].startswith('click['),
            estimate=info['estimate_score'],
            obs_str=ob.replace('\n', '[SEP]'),
            goal_str=info['goal'],
            image_feat=info.get('image_feat'),
        )

    def encode(self, observation, max_length=512) -> List[int]:
        observation = observation.lower().replace('"', '').replace("'", '').strip()
        observation = observation.replace('[sep]', '[SEP]')
        return self.tokenizer.encode(observation, truncation=True, max_length=max_length)

    def decode(self, act) -> str:
        act = self.tokenizer.decode(act, skip_special_tokens=True)
        return act.replace(' [ ', '[').replace(' ]', ']')

    def encode_valids(self, valids, max_length=64):
        return [[self.encode(a, max_length=max_length) for a in valid] for valid in valids]

    def act(self, states, valid_acts, method, state_strs=None, eps=0.1):
        act_ids = self.encode_valids(valid_acts)
        act_values, act_sizes, values = self.network.rl_forward(states, act_ids, value=True, act=True)
        act_values = act_values.split(act_sizes)

        if method == 'softmax':
            act_probs = [F.softmax(v, dim=0) for v in act_values]
            act_idxs = [torch.multinomial(p, num_samples=1).item() for p in act_probs]
        elif method == 'greedy':
            act_idxs = [v.argmax(dim=0).item() for v in act_values]
        elif method == 'eps':
            act_idxs = [
                v.argmax(dim=0).item() if random.random() > eps else random.randint(0, len(v) - 1)
                for v in act_values
            ]
        else:
            raise ValueError(f'Unknown method: {method}')

        acts = [acts[idx] for acts, idx in zip(act_ids, act_idxs)]
        act_strs, act_ids = [], []
        for act, idx, valids in zip(acts, act_idxs, valid_acts):
            if torch.is_tensor(act):
                act = act.tolist()
            if 102 in act:
                act = act[:act.index(102) + 1]
            act_ids.append(act)
            act_strs.append(valids[idx] if idx is not None else self.decode(act))
        return act_strs, act_ids, values

    def update(self, transitions, last_values, step=None, rewards_invdy=None):
        returns, advs = discount_reward(transitions, last_values, self.gamma)
        stats_global = defaultdict(float)
        for transition, adv in zip(transitions, advs):
            stats = {}
            log_valid, valid_sizes = self.network.rl_forward(transition.state, transition.valid_acts)
            act_values = log_valid.split(valid_sizes)
            log_a = torch.stack([
                values[acts.index(act)]
                for values, acts, act in zip(act_values, transition.valid_acts, transition.act)
            ])
            stats['loss_pg'] = -(log_a * adv.detach()).mean()
            stats['loss_td'] = adv.pow(2).mean()
            stats['loss_il'] = -log_valid.mean()
            stats['loss_en'] = (log_valid * log_valid.exp()).mean()
            for k in stats:
                stats[k] = self.w[k] * stats[k] / len(transitions)
            stats['loss'] = sum(stats[k] for k in stats)
            stats['returns'] = torch.stack(returns).mean() / len(transitions)
            stats['advs'] = torch.stack(advs).mean() / len(transitions)
            stats['loss'].backward()
            stats['gradnorm_unclipped'] = sum(
                p.grad.norm(2).item() for p in self.network.parameters() if p.grad is not None)
            nn.utils.clip_grad_norm_(self.network.parameters(), self.clip)
            stats['gradnorm_clipped'] = sum(
                p.grad.norm(2).item() for p in self.network.parameters() if p.grad is not None)
            for k, v in stats.items():
                stats_global[k] += v.item() if torch.is_tensor(v) else v
            del stats
        self.optimizer.step()
        self.optimizer.zero_grad()
        return stats_global

    def load(self):
        try:
            self.network = torch.load(os.path.join(self.save_path, 'model.pt'))
        except Exception as e:
            print('Error loading model.', e)

    def save(self):
        try:
            torch.save(self.network, os.path.join(self.save_path, 'model.pt'))
        except Exception as e:
            print('Error saving model.', e)
