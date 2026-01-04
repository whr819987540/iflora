import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
import torch
import pickle

from itertools import islice
from datasets import load_dataset
from time import time

from data_manager.text_classification_data_manager import TextClassificationDataManager
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor
from idea.base import Base

class ClientBase(Base):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)
        self.init_profile()
        self.init_model()
        self.init_dataset()
        self.sample_num = 0
        self.optimizer_state_dict = None
        self.train_dataloader_start_index = 0

    def init_profile(self):
        path = os.path.join(EELORA_HOME, "data/client_device_capacity")
        with open(path, "rb") as f:
            res = pickle.load(f)

        self.profile = res[self.rank]

    def save_optimizer_state_dict(self, optimizer):
        if self.args.optimizer == "adam":
            self.optimizer_state_dict = optimizer.state_dict()

    def load_optimizer_state_dict(self, optimizer):
        if self.args.optimizer == "adam":
            if self.optimizer_state_dict is not None:
                optimizer.load_state_dict(self.optimizer_state_dict)

    def train(self):
        if self.args.use_lora:
            return self.lora_train()
        else:
            return self.fft_train()

    def _move_to_device(self, optimizer, device):
        for state in optimizer.state.values():
            if isinstance(state, torch.Tensor):
                state.data = state.data.to(device)
                if state._grad is not None:
                    state._grad.data = state._grad.data.to(device)

        return optimizer

    def fft_train(self, model):
        model.train()
        optimizer = self.get_optimizer(model)
        self.load_optimizer_state_dict(optimizer)

        loss_function = self.get_loss_function()

        metrics = {
            'train_correct': 0,
            'train_loss': 0,
            'train_total': 0
        }
        for local_step in range(self.args.local_steps):     
            for batch_index, batch in enumerate(
                islice(
                    self.train_dataloader, 
                    self.train_dataloader_start_index, 
                    None,
                ),
                start=self.train_dataloader_start_index,
            ):
                self.logger.info(f"[{self.rank}] batch: {self.train_dataloader_start_index}/{len(self.train_dataloader)}")
                
                optimizer.zero_grad()
                
                x = batch[1].to(self.device)
                labels = batch[4].to(self.device)
                output = model(x)
                logits = output[0] 
                
                loss = loss_function(logits.view(-1, self.num_labels), labels.view(-1))
                loss.backward()
                optimizer.step()

                _, predicted = torch.max(logits, -1)
                correct = predicted.eq(labels).sum()

                metrics['train_correct'] += correct.item()
                metrics['train_loss'] += loss.item() * labels.size(0)
                metrics['train_total'] += labels.size(0)

                self.train_dataloader_start_index += 1
                
                if self.train_dataloader_start_index >= len(self.train_dataloader):
                    self.train_dataloader_start_index = 0
                break

        self.save_optimizer_state_dict(optimizer)

        return model, metrics

    def lora_train(self, lora_model, gpu_id):
        self.logger.info(f"lr {self.args.lr}")
        result = (None, None)
        while True:
            try:
                if self.args.epochs > 0:
                    result = self.lora_train_epoch(lora_model, gpu_id)
                    break
                elif self.args.local_steps > 0:
                    
                    result = self.lora_train_iteration(lora_model, gpu_id)
                    break
                else:
                    raise ValueError
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                self.logger.error(f"OOM error, retry with CPU")
                
                break
            except Exception as e:
                self.logger.error(f"Unknown Error: {e}")
                break

        return result

    def lora_train_iteration(self, lora_model, gpu_id):
        if gpu_id >= 0:
            device = torch.device(f"cuda:{gpu_id}")
        else:
            device = torch.device("cpu")
        lora_model.to(device)
        lora_model.train()
        
        optimizer = self.get_optimizer(lora_model)
        self.load_optimizer_state_dict(optimizer)
        loss_function = self.get_loss_function()

        train_metrics = {
            'train_correct': 0,
            'train_loss': 0,
            'train_total': 0
        }
        step_loss = 0
        
        forward_time_list = []
        backward_time_list = []
        for local_step in range(self.args.local_steps):
            epoch_loss = 0
            correct = 0
            epoch_sample_number = 0
            if self.args.model_type == "t5":
                
                accum_times = 0
                while True:

                    x = self.train_dataset['article'][self.train_dataloader_start_index:self.train_dataloader_start_index + self.args.train_batch_size]
                    y = self.train_dataset['article'][self.train_dataloader_start_index:self.train_dataloader_start_index + self.args.train_batch_size]
                    inputs = self.tokenizer(
                        x, return_tensors='pt', truncation=True, 
                        padding='max_length', max_length=self.args.max_seq_length
                    )
                    labels = self.tokenizer(
                        y, return_tensors='pt',truncation=True, 
                        padding='max_length', max_length=self.args.max_seq_length
                    )['input_ids']
                    labels[labels == self.tokenizer.pad_token_id] = -100
                    inputs = inputs.to(device)
                    labels = labels.to(device)
                    outputs = lora_model(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask, 
                        labels=labels
                    )
                    loss = outputs.loss
                    loss = loss / self.args.gradient_accumulation_steps
                    epoch_loss += loss.item() * len(x)
                    loss.backward()
                    epoch_sample_number += self.args.train_batch_size
                    self.train_dataloader_start_index += self.args.train_batch_size

                    if self.train_dataloader_start_index >= len(self.train_dataset['article']):
                        self.train_dataloader_start_index = 0

                    accum_times += 1
                    if accum_times % self.args.gradient_accumulation_steps == 0:
                        optimizer.step()
                        optimizer.zero_grad()
                        break
            elif self.args.model_type in ["llama3.2", "gemma2"]:

                steps = 0
                for batch_index, batch in enumerate(
                    islice(
                        self.train_dataloader, 
                        self.train_dataloader_start_index, 
                        None,
                    ),
                    start=self.train_dataloader_start_index,
                ):
                    input_ids_list = batch["input_ids"].to(device)
                    attention_mask_list = batch["attention_mask"].to(device)
                    labels_list = batch["labels"].to(device)
                    
                    forward_start = time()
                    outputs = lora_model(input_ids=input_ids_list, attention_mask=attention_mask_list, labels=labels_list)
                    forward_end = time()
                    forward_time_list.append(forward_end - forward_start)
                    loss = outputs.loss / self.args.accumulate_steps
                    backward_start = time()
                    loss.backward()
                    backward_end = time()
                    backward_time_list.append(backward_end - backward_start)
                    epoch_loss += loss.item() * len(input_ids_list) * self.args.accumulate_steps
                    epoch_sample_number += len(input_ids_list)

                    self.train_dataloader_start_index += 1
                    if self.train_dataloader_start_index >= len(self.train_dataloader):
                        self.train_dataloader_start_index = 0

                    steps += 1
                    if steps == self.args.accumulate_steps:
                        optimizer.step()
                        optimizer.zero_grad()
                        break
            else:
                
                for batch_index, batch in enumerate(
                    islice(
                        self.train_dataloader, 
                        self.train_dataloader_start_index, 
                        None,
                    ),
                    start=self.train_dataloader_start_index,
                ):
                    self.logger.info(f"rank: {self.rank}, batches: {self.train_dataloader_start_index}/{len(self.train_dataloader)}, {local_step}/{self.args.local_steps}")
                    
                    optimizer.zero_grad()
                    lora_model.model.zero_grad()

                    x = batch[1].to(device)
                    labels = batch[4].to(device)
                    output = lora_model(x)
                    logits = output[0] 
                    loss = loss_function(logits, labels)

                    y_pred = logits.argmax(dim=1)  
                    correct += y_pred.eq(labels).long().sum().item() 
                    epoch_sample_number += len(labels)
                    
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item() * len(batch)

                    self.train_dataloader_start_index += 1
                    
                    if self.train_dataloader_start_index >= len(self.train_dataloader):
                        self.train_dataloader_start_index = 0
                    break

            train_metrics['train_correct'] += correct
            train_metrics['train_loss'] += epoch_loss
            train_metrics['train_total'] += epoch_sample_number

        self.save_optimizer_state_dict(optimizer)

        return lora_model, train_metrics

    def lora_train_epoch(self, lora_model, gpu_id):
        device = torch.device(f"cuda:{gpu_id}")
        lora_model.to(device)
        lora_model.train()
        
        optimizer = self.get_optimizer(lora_model)
        self.load_optimizer_state_dict(optimizer)
        loss_function = self.get_loss_function()

        train_metrics = {
            'train_correct': 0,
            'train_loss': 0,
            'train_total': 0
        }
        for epoch in range(self.args.epochs):
            epoch_loss = 0
            correct = 0
            epoch_sample_number = 0
            for batch_index, batch in enumerate(self.train_dataloader):
                optimizer.zero_grad()
                lora_model.model.zero_grad()

                x = batch[1].to(device)
                labels = batch[4].to(device)
                output = lora_model(x)
                logits = output[0] 
                loss = loss_function(logits, labels)

                y_pred = logits.argmax(dim=1)  
                correct += y_pred.eq(labels).long().sum().item() 
                epoch_sample_number += len(labels)
                
                loss.backward()
                optimizer.step()
                epoch_loss += loss * len(batch)

            train_metrics['train_correct'] += correct
            train_metrics['train_loss'] += epoch_loss
            train_metrics['train_total'] += epoch_sample_number

        self.save_optimizer_state_dict(optimizer)

        return lora_model, train_metrics

def lora_train_client(client:ClientBase, copy_model, gpu_id):

    train_result = client.lora_train(lora_model=copy_model, gpu_id=gpu_id)
    return (client, train_result)
