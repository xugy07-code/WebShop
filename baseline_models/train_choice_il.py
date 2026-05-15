"""
Imitation Learning (IL) training for WebShop BERT action-choice model.

Trains BertModelForWebshop to select the correct action from a list of
candidates at each step, using human-annotated trajectories.
"""
import argparse
import json
import logging
import math
import os
import random
from pathlib import Path

import datasets
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from transformers import (
    AdamW,
    AutoTokenizer,
    SchedulerType,
    get_scheduler,
)

import wandb

from models.bert import BertModelForWebshop, BertConfigForWebshop

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Tokenizer (module-level so dataset helpers can use it)
# ---------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased', truncation_side='left')
tokenizer.add_tokens(
    ['[button]', '[button_]', '[clicked button]', '[clicked button_]'],
    special_tokens=True,
)

PATH = './data/il_trajs_finalized_images.jsonl'
MEM_PATH = './data/il_trajs_mem_finalized_images.jsonl'
HUMAN_GOAL_PATH = './data/human_goals.json'

# Data splits (by human goal index)
SPLIT_RANGES = {
    'train': lambda n: range(1500, n),
    'eval':  lambda n: range(500, 1500),
    'test':  lambda n: range(0, 500),
    'all':   lambda n: range(0, n),
}


def process(s: str) -> str:
    s = s.lower().replace('"', '').replace("'", '').strip()
    return s.replace('[sep]', '[SEP]')


def process_goal(state: str) -> str:
    state = state.lower().replace('"', '').replace("'", '')
    state = state.replace('amazon shopping game\ninstruction:', '').replace('webshop\ninstruction:', '')
    state = state.replace('\n[button] search [button_]', '').strip()
    if ', and price lower than' in state:
        state = state.split(', and price lower than')[0]
    return state


def get_data(split, mem=False, filter_search=True):
    path = MEM_PATH if mem else PATH
    print(f'Loading data from {path}')
    with open(path) as f:
        json_list = list(f)

    human_goals = json.load(open(HUMAN_GOAL_PATH))
    random.seed(233)
    random.shuffle(json_list)

    goal_range = SPLIT_RANGES.get(split, SPLIT_RANGES['all'])(len(human_goals))

    state_list, action_list, idx_list, size_list, image_list = [], [], [], [], []
    num_trajs = bad = cnt = 0

    for json_str in json_list:
        result = json.loads(json_str)
        s = process_goal(result['states'][0])
        assert s in human_goals, s
        if human_goals.index(s) not in goal_range:
            continue
        num_trajs += 1
        if 'images' not in result:
            result['images'] = [0] * len(result['states'])
        for state, valid_acts, idx, image in zip(
            result['states'], result['available_actions'],
            result['action_idxs'], result['images']
        ):
            cnt += 1
            if filter_search and idx == -1:
                continue
            state_list.append(state)
            image_list.append([0.] * 512 if image == 0 else image)
            if len(valid_acts) > 20:
                bad += 1
                new_idxs = list(range(6)) + random.sample(range(6, len(valid_acts)), 10)
                if idx not in new_idxs:
                    new_idxs.append(idx)
                new_idxs = sorted(new_idxs)
                valid_acts = [valid_acts[i] for i in new_idxs]
                idx = new_idxs.index(idx)
            action_list.extend(valid_acts)
            idx_list.append(idx)
            size_list.append(len(valid_acts))

    print(f'num of {split} trajs: {num_trajs}')
    print(f'total transitions / bad: {cnt} / {bad}')
    state_list = list(map(process, state_list))
    action_list = list(map(process, action_list))
    return state_list, action_list, idx_list, size_list, image_list


def get_dataset(split, mem=False):
    states, actions, idxs, sizes, images = get_data(split, mem)
    state_enc = tokenizer(states, padding='max_length', max_length=512, truncation=True, return_tensors='pt')
    action_enc = tokenizer(actions, padding='max_length', max_length=128, truncation=True, return_tensors='pt')
    return Dataset.from_dict({
        'state_input_ids': state_enc['input_ids'],
        'state_attention_mask': state_enc['attention_mask'],
        'action_input_ids': action_enc['input_ids'].split(sizes),
        'action_attention_mask': action_enc['attention_mask'].split(sizes),
        'sizes': sizes,
        'images': torch.tensor(images),
        'labels': idxs,
    })


def data_collator(batch):
    state_input_ids, state_attention_mask = [], []
    action_input_ids, action_attention_mask = [], []
    sizes, labels, images = [], [], []
    for sample in batch:
        state_input_ids.append(sample['state_input_ids'])
        state_attention_mask.append(sample['state_attention_mask'])
        action_input_ids.extend(sample['action_input_ids'])
        action_attention_mask.extend(sample['action_attention_mask'])
        sizes.append(sample['sizes'])
        labels.append(sample['labels'])
        images.append(sample['images'])
    max_state_len = max(sum(x) for x in state_attention_mask)
    max_action_len = max(sum(x) for x in action_attention_mask)
    return {
        'state_input_ids': torch.tensor(state_input_ids)[:, :max_state_len],
        'state_attention_mask': torch.tensor(state_attention_mask)[:, :max_state_len],
        'action_input_ids': torch.tensor(action_input_ids)[:, :max_action_len],
        'action_attention_mask': torch.tensor(action_attention_mask)[:, :max_action_len],
        'sizes': torch.tensor(sizes),
        'images': torch.tensor(images),
        'labels': torch.tensor(labels),
    }


def parse_args():
    parser = argparse.ArgumentParser(description='IL training for WebShop BERT model')
    parser.add_argument('--output_dir', type=str, default='./ckpts/web_click')
    parser.add_argument('--per_device_train_batch_size', type=int, default=1)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--num_train_epochs', type=int, default=10)
    parser.add_argument('--max_train_steps', type=int, default=None)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=32)
    parser.add_argument('--lr_scheduler_type', type=SchedulerType, default='linear',
                        choices=['linear', 'cosine', 'cosine_with_restarts', 'polynomial', 'constant', 'constant_with_warmup'])
    parser.add_argument('--num_warmup_steps', type=int, default=0)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--checkpointing_steps', type=str, default='epoch')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None)
    parser.add_argument('--with_tracking', type=int, default=1)
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--mem', type=int, default=0, help='State with memory')
    parser.add_argument('--image', type=int, default=1, help='State with image')
    parser.add_argument('--pretrain', type=int, default=1, help='Pretrained BERT or not')
    return parser.parse_args()


def main():
    args = parse_args()
    accelerator = Accelerator()
    wandb.init(project='bert_il', config=args, name=args.output_dir)

    logging.basicConfig(
        format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
        datefmt='%m/%d/%Y %H:%M:%S',
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    config = BertConfigForWebshop(image=args.image, pretrain_bert=args.pretrain)
    model = BertModelForWebshop(config)

    train_dataset = get_dataset('train', mem=args.mem)
    eval_dataset = get_dataset('eval', mem=args.mem)

    for index in random.sample(range(len(train_dataset)), 3):
        logger.info(f'Sample {index} of training set: {train_dataset[index]}.')

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator,
        batch_size=args.per_device_train_batch_size)
    eval_dataloader = DataLoader(
        eval_dataset, collate_fn=data_collator,
        batch_size=args.per_device_eval_batch_size)

    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0},
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type, optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

    checkpointing_steps = args.checkpointing_steps
    if isinstance(checkpointing_steps, str) and checkpointing_steps.isdigit():
        checkpointing_steps = int(checkpointing_steps)

    from datasets import load_metric
    metric = load_metric('accuracy')

    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info('***** Running training *****')
    logger.info(f'  Num examples = {len(train_dataset)}')
    logger.info(f'  Num Epochs = {args.num_train_epochs}')
    logger.info(f'  Batch size per device = {args.per_device_train_batch_size}')
    logger.info(f'  Total train batch size = {total_batch_size}')
    logger.info(f'  Gradient accumulation steps = {args.gradient_accumulation_steps}')
    logger.info(f'  Total optimization steps = {args.max_train_steps}')

    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0

    if args.resume_from_checkpoint:
        accelerator.print(f'Resumed from checkpoint: {args.resume_from_checkpoint}')
        accelerator.load_state(args.resume_from_checkpoint)
        path = os.path.basename(args.resume_from_checkpoint)
        training_difference = os.path.splitext(path)[0]
        if 'epoch' in training_difference:
            starting_epoch = int(training_difference.replace('epoch_', '')) + 1
            resume_step = None
        else:
            resume_step = int(training_difference.replace('step_', ''))
            starting_epoch = resume_step // len(train_dataloader)
            resume_step -= starting_epoch * len(train_dataloader)

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        total_loss = total_step = 0

        for step, batch in enumerate(train_dataloader):
            if args.resume_from_checkpoint and epoch == starting_epoch:
                if resume_step is not None and step < resume_step:
                    completed_steps += 1
                    continue
            outputs = model(**batch)
            loss = outputs.loss
            total_loss += loss.detach().float()
            total_step += 1
            loss = loss / args.gradient_accumulation_steps
            accelerator.backward(loss)

            metric.add_batch(
                predictions=torch.stack([logit.argmax(dim=0) for logit in outputs.logits]),
                references=batch['labels'],
            )

            if step % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                completed_steps += 1

                if args.with_tracking and args.logging_steps > 0 and completed_steps % args.logging_steps == 0:
                    train_metric = metric.compute()
                    wandb.log({'train_accuracy': train_metric, 'train_loss': total_loss / total_step,
                               'train_step': completed_steps})
                    total_loss = total_step = 0

            if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:
                output_dir = os.path.join(args.output_dir, f'step_{completed_steps}') if args.output_dir else f'step_{completed_steps}'
                accelerator.save_state(output_dir)

            if completed_steps >= args.max_train_steps:
                break

        # Eval
        model.eval()
        total_loss = total_step = samples_seen = 0
        if len(metric) > 0:
            metric.compute()

        for step, batch in enumerate(eval_dataloader):
            with torch.no_grad():
                outputs = model(**batch)
            predictions = torch.stack([logit.argmax(dim=0) for logit in outputs.logits])
            predictions, references = accelerator.gather((predictions, batch['labels']))
            if accelerator.num_processes > 1 and step == len(eval_dataloader):
                predictions = predictions[:len(eval_dataloader.dataset) - samples_seen]
                references = references[:len(eval_dataloader.dataset) - samples_seen]
            else:
                samples_seen += references.shape[0]
            metric.add_batch(predictions=predictions, references=references)
            total_loss += outputs.loss.detach().float()
            total_step += 1

        eval_metric = metric.compute()
        logger.info(f'epoch {epoch}: {eval_metric}')
        if args.with_tracking:
            wandb.log({'eval_accuracy': eval_metric, 'eval_loss': total_loss / total_step,
                       'epoch': epoch, 'epoch_step': completed_steps})

        if args.checkpointing_steps == 'epoch':
            output_dir = os.path.join(args.output_dir, f'epoch_{epoch}') if args.output_dir else f'epoch_{epoch}'
            os.makedirs(output_dir, exist_ok=True)
            torch.save(accelerator.unwrap_model(model).state_dict(), os.path.join(output_dir, 'model.pth'))

    if args.output_dir is not None:
        with open(os.path.join(args.output_dir, 'all_results.json'), 'w') as f:
            json.dump({'eval_accuracy': eval_metric['accuracy']}, f)


if __name__ == '__main__':
    main()
