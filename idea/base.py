import torch
import json
import h5py
import re
import os
import numpy as np
import time
import requests

from torch.nn import CrossEntropyLoss
from copy import deepcopy
from collections import deque
from matplotlib import pyplot as plt
from itertools import islice
from enum import Enum, auto
from peft import LoraConfig, PeftModel, get_peft_model, TaskType
from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter
from datasets import load_dataset, Dataset
import multiprocessing as mp

from experiments.distributed.transformer_exps.initializer import create_model_o
from model.transformer.model_args import ClassificationArgs
from data_manager.text_classification_data_manager import TextClassificationDataManager
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor

train_dataset = None

def load_attributes(data_path):
    data_file = h5py.File(data_path, "r", swmr=True)
    attributes = json.loads(data_file["attributes"][()])
    data_file.close()
    return attributes   

def get_object_attr(object, attr):
    for a in attr.split("."):
        object = getattr(object, a)
    return object

def set_object_attr(obj, attr, value):
    attrs = attr.split(".")
    for a in attrs[:-1]:
        obj = getattr(obj, a)
    setattr(obj, attrs[-1], value)

def time_evaluate(args, rank, model):
    selected_modules = {}
    for name, params in model.named_parameters():
        if params.requires_grad:
            selected_modules[name] = params
    
    url = "http://192.168.124.106:20000/time"
    data = {
        "selected_modules": selected_modules,
        "args": args,
        "rank": rank,
    }
    response = requests.post(url, json=data, timeout=600)
    response_data = response.json()
    communication_time, computation_time = response_data["communication_time"], response_data["computation_time"]

    return communication_time, computation_time

def parse_squad_answer(answer):
    
    answer = answer.replace("array", "np.array").replace("dtype=int32", "dtype=np.int32")
    answer = eval(answer)
    return answer

def get_preprocess_function(model_name, dataset_name, is_server=False):
    function_map = {
        "squad2.0" : {
            "Llama-3.2-3B-Instruct": preprocess_squad2_0_llama3_2,
            "gemma-2-2b-it": preprocess_squad2_0_gemma_2,
        },
        "wmt19" : {
            "Llama-3.2-3B-Instruct": preprocess_wmt_llama3_2,
        },
        "gigaword" : {
            "Llama-3.2-3B-Instruct": preprocess_gigaword_llama3_2,
        },
        "xsum" : {
            "Llama-3.2-3B-Instruct": preprocess_xsum_llama3_2,
        },
        "samsum" : {
            "Llama-3.2-3B-Instruct": preprocess_samsum_llama3_2,
        }
    }
    return function_map[dataset_name][model_name](is_server)

def preprocess_squad2_0_llama3_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer):
            questions, contexts, answers = examples["question"], examples["context"], examples["answers"]
            inputs, targets = [], []
            for question, context, answer in zip(questions, contexts, answers):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should answer the following question using the shortest possible substring from the provided context. You should just give me the answer without any additional information. If the answer is not in the context, the answer should be 'NA''."
                    },
                    {
                        "role": "user",
                        "content": f"Context: {context} Question: {question}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                targets.append(parse_squad_answer(answer)["text"])
                
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded["answers"] = targets
            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer):
            questions, contexts, answers = examples["question"], examples["context"], examples["answers"]
            inputs, targets, totals = [], [], []
            for question, context, answer in zip(questions, contexts, answers):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should answer the following question using the shortest possible substring from the provided context. You should just give me the answer without any additional information. If the answer is not in the context, the answer should be 'NA''."
                    },
                    {
                        "role": "user",
                        "content": f"Context: {context} Question: {question}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                target_text = parse_squad_answer(answer)["text"][0]
                inputs.append(input_text)
                targets.append(target_text)
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

def preprocess_gigaword_llama3_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer):
            documents, summaries = examples["document"], examples["summary"]
            inputs, targets = [], []
            for document, summary in zip(documents, summaries):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should generate a concise headline for the following article. You should just give me the headline without any additional information."
                    },
                    {
                        "role": "user",
                        "content": f"Article: {document}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                targets.append(summary)
                
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded["summaries"] = targets
            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer):
            documents, summaries = examples["document"], examples["summary"]
            inputs, targets, totals = [], [], []
            for document, summary in zip(documents, summaries):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should generate a concise headline for the following article. You should just give me the headline without any additional information."
                    },
                    {
                        "role": "user",
                        "content": f"Article: {document}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                target_text = summary
                inputs.append(input_text)
                targets.append(target_text)
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

def preprocess_xsum_llama3_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer):
            documents, summaries = examples["document"], examples["summary"]
            inputs, targets = [], []
            for document, summary in zip(documents, summaries):
                message = [
                    {
                        "role": "system",
                        
                        "content": "You are a helpful, respectful and honest assistant. You should generate a concise, one-sentence summary of the following article without including any additional information."
                    },
                    {
                        "role": "user",
                        "content": f"Article: {document}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                targets.append(summary)
                
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
                
            )
            inputs_encoded["summaries"] = targets
            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer):
            documents, summaries = examples["document"], examples["summary"]
            inputs, targets, totals = [], [], []
            for document, summary in zip(documents, summaries):
                message = [
                    {
                        "role": "system",

                        "content": "You are a helpful, respectful and honest assistant. You should generate a concise, one-sentence summary of the following article without including any additional information."
                    },
                    {
                        "role": "user",
                        "content": f"Article: {document}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                target_text = summary
                inputs.append(input_text)
                targets.append(target_text)
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

def preprocess_samsum_llama3_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer):
            dialogues, summaries = examples["dialogue"], examples["summary"]
            inputs, targets = [], []
            for dialogue, summary in zip(dialogues, summaries):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should summarize the following dialogue without including any additional information. The summary should be a concise brief of what people talk about in the conversation in third person."

                    },
                    {
                        "role": "user",
                        
                        "content": f"Article: {dialogue}",
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                targets.append(summary)
                
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
                
            )
            inputs_encoded["summaries"] = targets
            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer):
            dialogues, summaries = examples["dialogue"], examples["summary"]
            inputs, targets, totals = [], [], []
            for dialogue, summary in zip(dialogues, summaries):
                message = [
                    {
                        "role": "system",
                        "content": "You are a helpful, respectful and honest assistant. You should summarize the following dialogue without including any additional information. The summary should be a concise brief of what people talk about in the conversation in third person."
                    },
                    {
                        "role": "user",
                        
                        "content": f"Article: {dialogue}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                target_text = summary
                inputs.append(input_text)
                targets.append(target_text)
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
                
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
                
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

def preprocess_squad2_0_gemma_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer):
            questions, contexts, answers = examples["question"], examples["context"], examples["answers"]
            inputs, targets = [], []
            for question, context, answer in zip(questions, contexts, answers):
                message = [
                    {
                        "role": "user",
                        "content": f"You should answer the following question using the shortest possible substring from the provided context. You should just give me the answer without any additional information. If the answer is not in the context, the answer should be 'NA''. Context: {context} Question: {question}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                targets.append(parse_squad_answer(answer)["text"])
                
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded["answers"] = targets
            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer):
            questions, contexts, answers = examples["question"], examples["context"], examples["answers"]
            inputs, targets, totals = [], [], []
            for question, context, answer in zip(questions, contexts, answers):
                message = [
                    {
                        "role": "user",
                        "content": f"You should answer the following question using the shortest possible substring from the provided context. You should just give me the answer without any additional information. If the answer is not in the context, the answer should be 'NA''. Context: {context} Question: {question}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                target_text = parse_squad_answer(answer)["text"][0]
                inputs.append(input_text)
                targets.append(target_text)
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

def preprocess_wmt_llama3_2(is_server=False):
    if is_server:
        def preprocess_function(examples, tokenizer, src_lang_type, tgt_lang_type):
            type_lang_map = {
                "en": "English",
                "de": "German",
            }

            examples = examples['translation']
            messages = []
            for example in examples:
                message = [
                    {
                        "role": "system",
                        "content": f"Translate the following {type_lang_map[src_lang_type]} text into {type_lang_map[tgt_lang_type]}, ensuring that the meaning is accurately conveyed and the translation is grammatically correct. You should just give me the translated text without any additional information."
                    },
                    {
                        "role": "user", 
                        "content": f"English text: {example[src_lang_type]}"
                    }
                ]
                messages.append(tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False))
            
            inputs_encoded = tokenizer(
                messages,
                truncation="longest_first",

                return_tensors='pt',
                padding="longest", 
            )
            inputs_encoded['translation'] = examples

            return inputs_encoded
    else:
        def preprocess_function(examples, tokenizer, src_lang_type, tgt_lang_type):
            examples = examples["translation"]
            inputs, totals = [], []
            for example in examples:
                message = [
                    {
                        "role": "system",
                        "content": f"Translate the following {example[src_lang_type]} text into {example[tgt_lang_type]}, ensuring that the meaning is accurately conveyed and the translation is grammatically correct. You should just give me the translated text without any additional information."
                    },
                    {
                        "role": "user", 
                        "content": f"English text: {example[src_lang_type]}"
                    }
                ]
                input_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                inputs.append(input_text)
                
                target_text = example[tgt_lang_type]
                message.append({
                    "role": "assistant",
                    "content": target_text,
                })
                total_text = tokenizer.apply_chat_template(message, add_generation_prompt=True, tokenize=False)
                totals.append(total_text)

            totals_encoded = tokenizer(
                totals,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            inputs_encoded = tokenizer(
                inputs,
                truncation="longest_first",
                return_tensors='pt',
                padding="longest",
            )
            
            prompt_input_ids = inputs_encoded["input_ids"]
            labels = totals_encoded["input_ids"].clone()
            mask = prompt_input_ids != tokenizer.pad_token_id
            labels[:, :mask.shape[1]] = torch.where(mask, -100, labels[:, :mask.shape[1]])
            
            totals_encoded["labels"] = labels
            
            return totals_encoded
        
    return preprocess_function

class Base:
    def __init__(self, args, rank, logger, writter):
        self.args = args
        self.rank = rank
        self.logger = logger
        self.writter = writter

        self.init_dataset_attributes()
        
        self.init_device()
        
        self.init_model_args()

    def init_dataset_attributes(self):
        
        if self.args.dataset in ["cnn_dailymail", "squad2.0", "wmt19", "gigaword", "samsum"]:
            self.num_labels = 0
            return
        
        with h5py.File(self.args.data_file_path, "r", swmr=True) as data_file:
            self.attributes = json.loads(data_file["attributes"][()])

        self.num_labels = len(self.attributes["label_vocab"])

        if self.rank == 0:
            self.sample_num = 0
        else:
            with h5py.File(self.args.partition_file_path, "r", swmr=True) as partition_file:
                self.sample_num = len(partition_file[self.args.partition_method]["partition_data"][f"{self.rank-1}"]["train"][()])

    def init_device(self):
        if torch.cuda.is_available() and self.args.gpu_id != -1:
            self.device = torch.device(f"cuda:{self.args.gpu_id}")
        else:
            self.device = torch.device("cpu")

    def init_dataset(self, is_server=False):
        global train_dataset
        if self.args.dataset == "cnn_dailymail":
            llm_path = "/home/whr/llm"
            dataset_path = os.path.join(llm_path, "dataset", self.args.dataset, "3.0.0")
            data_files = {
                "train": os.path.join(dataset_path, "train-*.parquet"),
                "validation": os.path.join(dataset_path, "validation-*.parquet"),
                "test": os.path.join(dataset_path, "test-*.parquet")
            }
            dataset = load_dataset("parquet", data_files=data_files)
            if is_server:
                self.test_dataset = dataset['validation'].shuffle(seed=self.args.manual_seed).select(range(self.args.eval_dataset_size))
            else:
                self.train_dataset = dataset['train']
                length = int(len(self.train_dataset) / self.args.client_num)
                self.train_dataset = self.train_dataset[self.rank*length:(self.rank+1)*length]
        elif self.args.dataset == "squad2.0":
            dataset_path = os.path.join(self.args.dataset_root_dir, "SQuAD2.0")
            from torch.utils.data import DataLoader
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, is_server)
            if is_server:
                raw_path = os.path.join(dataset_path, "validation_no_empty_answer.json")
                preprocessed_path = os.path.join(dataset_path, f"validation_no_empty_answer_preprocessed_{self.args.model_name}_BS={self.args.eval_batch_size}.json")
                
                self.logger.debug("read dataset")
                
                if os.path.exists(preprocessed_path):
                    self.test_dataset = Dataset.from_json(preprocessed_path)
                else:

                    self.test_dataset = Dataset.from_json(raw_path)
                    self.logger.debug("preprocess dataset")
                    self.test_dataset = self.test_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.eval_batch_size,
                        remove_columns=["id", "title", "context", "question"],
                        fn_kwargs={"tokenizer":self.tokenizer},
                        
                    )

                    self.test_dataset.to_json(preprocessed_path)
                self.logger.debug("convert to tensor")
                tmp_test_dataset = deepcopy(self.test_dataset).remove_columns(["answers"])
                tmp_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
                self.test_dataloader = DataLoader(tmp_test_dataset, shuffle=False, batch_size=self.args.eval_batch_size)
                self.test_sample_number = len(self.test_dataset)
                self.logger.debug("convert is done")
            else:
                raw_path = os.path.join(dataset_path, "train_no_empty_answer.json")
                preprocessed_path = os.path.join(dataset_path, f"train_no_empty_answer_preprocessed_{self.args.model_name}_BS={self.args.train_batch_size}_rank={self.rank}.json")
                
                if os.path.exists(preprocessed_path):
                    self.train_dataset = Dataset.from_json(preprocessed_path)
                else:

                    if train_dataset is None:
                        train_dataset = Dataset.from_json(raw_path)
                        train_dataset = train_dataset.shuffle(seed=self.args.manual_seed)

                    self.train_dataset = train_dataset.shard(num_shards=self.args.client_num, index=self.rank-1, contiguous=True)

                    self.train_dataset = self.train_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.train_batch_size,
                        remove_columns=["id", "title", "context", "question", "answers"],
                        fn_kwargs={"tokenizer":self.tokenizer},
                        
                    )
                    self.train_dataset.to_json(preprocessed_path)
                
                self.train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
                self.train_dataloader = DataLoader(self.train_dataset, shuffle=False, batch_size=self.args.train_batch_size, drop_last=True)
        elif self.args.dataset == "gigaword":
            dataset_path = os.path.join(self.args.dataset_root_dir, "gigaword")
            from torch.utils.data import DataLoader
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, is_server)
            
            if is_server:
                preprocessed_path = os.path.join(dataset_path, f"test_preprocessed_{self.args.model_name}_BS={self.args.eval_batch_size}.json")
                
                self.logger.debug("read dataset")
                if os.path.exists(preprocessed_path):
                    self.test_dataset = Dataset.from_json(preprocessed_path)
                else:

                    dataset = load_dataset(dataset_path, trust_remote_code=True)
                    self.test_dataset = dataset['test']
                    self.logger.debug("preprocess dataset")

                    self.test_dataset = self.test_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.eval_batch_size,
                        remove_columns=["document", "summary"],
                        fn_kwargs={"tokenizer":self.tokenizer}
                    )
                    self.test_dataset.to_json(preprocessed_path)
                self.logger.debug("convert to tensor")
                tmp_test_dataset = deepcopy(self.test_dataset).remove_columns(["summaries"])
                tmp_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
                self.test_dataloader = DataLoader(tmp_test_dataset, shuffle=False, batch_size=self.args.eval_batch_size)
                self.test_sample_number = len(self.test_dataset)
                self.logger.debug("convert is done")
            else:
                preprocessed_path = os.path.join(dataset_path, f"train_preprocessed_{self.args.model_name}_BS={self.args.train_batch_size}_rank={self.rank}.json")
                if os.path.exists(preprocessed_path):
                    self.train_dataset = Dataset.from_json(preprocessed_path)
                else:
                    if train_dataset is None:
                        dataset = load_dataset(dataset_path, trust_remote_code=True)
                        train_dataset = dataset['train']
                        train_dataset = train_dataset.shuffle(seed=self.args.manual_seed)
                    self.train_dataset = train_dataset.shard(num_shards=self.args.client_num, index=self.rank-1, contiguous=True)
                    self.train_dataset = self.train_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.train_batch_size,
                        remove_columns=["document", "summary"],
                        fn_kwargs={"tokenizer":self.tokenizer},
                        
                    )
                    self.train_dataset.to_json(preprocessed_path)
                
                self.train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
                self.train_dataloader = DataLoader(self.train_dataset, shuffle=False, batch_size=self.args.train_batch_size, drop_last=True)
        elif self.args.dataset == "samsum":
            dataset_path = os.path.join(self.args.dataset_root_dir, "samsum/data")
            from torch.utils.data import DataLoader
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, is_server)
            
            if is_server:
                preprocessed_path = os.path.join(dataset_path, f"test_preprocessed_{self.args.model_name}_BS={self.args.eval_batch_size}.json")
                
                self.logger.debug("read dataset")
                if os.path.exists(preprocessed_path):

                    self.test_dataset = Dataset.from_json(preprocessed_path)
                else:
                    self.test_dataset = load_dataset(
                        'json',
                        data_files={
                            'test': os.path.join(dataset_path, "test.json"),
                        }
                    )['test']
                    self.logger.debug("preprocess dataset")

                    self.test_dataset = self.test_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.eval_batch_size,
                        remove_columns=["dialogue", "summary", "id"],
                        fn_kwargs={"tokenizer":self.tokenizer},
                        load_from_cache_file=False,  
                    )
                    self.test_dataset.to_json(preprocessed_path)
                self.logger.debug("convert to tensor")
                tmp_test_dataset = deepcopy(self.test_dataset).remove_columns(["summaries"])
                tmp_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
                self.test_dataloader = DataLoader(tmp_test_dataset, shuffle=False, batch_size=self.args.eval_batch_size)
                self.test_sample_number = len(self.test_dataset)
                self.logger.debug("convert is done")
            else:
                preprocessed_path = os.path.join(dataset_path, f"train_preprocessed_{self.args.model_name}_BS={self.args.train_batch_size}_rank={self.rank}_total={self.args.client_num}.json")
                if os.path.exists(preprocessed_path):
                    self.train_dataset = Dataset.from_json(preprocessed_path)
                else:
                    if train_dataset is None:
                        train_dataset = load_dataset(
                            'json',
                            data_files={
                                'train': os.path.join(dataset_path, "train.json"),
                            }
                        )['train']
                        train_dataset = train_dataset.shuffle(seed=self.args.manual_seed)
                    self.train_dataset = train_dataset.shard(num_shards=self.args.client_num, index=self.rank-1, contiguous=True)
                    self.train_dataset = self.train_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.train_batch_size,
                        remove_columns=["dialogue", "summary", "id"],
                        fn_kwargs={"tokenizer":self.tokenizer},
                        load_from_cache_file=False,  
                    )
                    self.train_dataset.to_json(preprocessed_path)
                
                self.train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
                self.train_dataloader = DataLoader(self.train_dataset, shuffle=False, batch_size=self.args.train_batch_size, drop_last=True)
        elif self.args.dataset == "wmt19":
            src_lang_type, tgt_lang_type = "en", "de"
            dataset_path = os.path.join(self.args.dataset_root_dir, "WMT19", "de-en")
            from torch.utils.data import DataLoader
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, is_server)
            if is_server:
                preprocessed_path = os.path.join(dataset_path, f"validation_preprocessed_{src_lang_type}-{tgt_lang_type}_{self.args.model_name}_BS={self.args.eval_batch_size}.json")
                self.logger.debug("read dataset")
                if os.path.exists(preprocessed_path):
                    self.test_dataset = Dataset.from_json(preprocessed_path)
                else:

                    self.test_dataset = load_dataset('parquet', data_files={'validation': os.path.join(dataset_path, 'validation-*.parquet')}, split="validation")
                    self.test_dataset = self.test_dataset.shuffle(seed=self.args.manual_seed)
                    self.logger.debug("preprocess dataset")
                    self.test_dataset = self.test_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.eval_batch_size,
                        fn_kwargs={
                            "tokenizer":self.tokenizer,
                            "src_lang_type":src_lang_type,
                            "tgt_lang_type":tgt_lang_type
                        },
                        
                    )

                    self.test_dataset.to_json(preprocessed_path)
                self.logger.debug("convert to tensor")
                tmp_test_dataset = deepcopy(self.test_dataset).remove_columns(["translation"])
                tmp_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
                self.test_dataloader = DataLoader(tmp_test_dataset, shuffle=False, batch_size=self.args.eval_batch_size)
                self.test_sample_number = len(self.test_dataset)
                self.logger.debug("convert is done")
            else:
                preprocessed_path = os.path.join(dataset_path, f"train_preprocessed_{src_lang_type}-{tgt_lang_type}_{self.args.model_name}_BS={self.args.train_batch_size}_rank={self.rank}.json")
                
                if os.path.exists(preprocessed_path):
                    while True:
                        try:
                            self.train_dataset = Dataset.from_json(preprocessed_path)
                            break
                        except:
                            time.sleep(3)
                else:

                    if train_dataset is None:
                        train_dataset = load_dataset('parquet', data_files={'train': os.path.join(dataset_path, 'train-*.parquet')}, split="train")
                        train_dataset = train_dataset.shuffle(seed=self.args.manual_seed)

                    self.train_dataset = train_dataset.shard(num_shards=self.args.client_num, index=self.rank-1, contiguous=True)

                    self.train_dataset = self.train_dataset.map(
                        preprocess_function,
                        batched=True,
                        batch_size=self.args.train_batch_size,
                        fn_kwargs={"tokenizer":self.tokenizer, "src_lang_type":"en", "tgt_lang_type":"de"},
                        num_proc=1,
                        
                    )
                    self.train_dataset.to_json(preprocessed_path)
                
                self.train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
                self.train_dataloader = DataLoader(self.train_dataset, shuffle=False, batch_size=self.args.train_batch_size, drop_last=True)
        else:
            
            preprocessor = TLMPreprocessor(
                args=self.model_args, 
                label_vocab=self.attributes["label_vocab"],
                tokenizer=self.tokenizer,
            )
            dm = TextClassificationDataManager(
                self.args,
                self.model_args,
                preprocessor,
                self.rank,
                self.args.client_num_per_round,
            )

            res = dm.load_federated_data(process_id=self.rank)
            if is_server:
                self.test_dataloader = res[2]
                self.test_sample_number = res[7]
            else:
                print(res[4].keys())
                self.train_dataloader = res[4][self.rank-1]
        
    def init_model_args(self):

        self.model_args = ClassificationArgs()
        self.model_args.model_name = self.args.model_name
        self.model_args.model_type = self.args.model_type
        self.model_args.load(self.model_args.model_name)
        self.model_args.model_root_dir = self.args.model_root_dir
        self.model_args.num_labels = self.num_labels
        self.model_args.update_from_dict(
            {
                "depth": self.args.depth,
                "width": self.args.width,
                "freq": self.args.freq,
                "fl_algorithm": self.args.fl_algorithm,
                "freeze_layers": self.args.freeze_layers,
                "epochs": self.args.epochs,
                "learning_rate": self.args.lr,
                "gradient_accumulation_steps": self.args.gradient_accumulation_steps,
                "do_lower_case": self.args.do_lower_case,
                "manual_seed": self.args.manual_seed,
                
                "reprocess_input_data": self.args.reprocess_input_data,
                "overwrite_output_dir": True,
                "max_seq_length": self.args.max_seq_length,
                "train_batch_size": self.args.train_batch_size,
                "eval_batch_size": self.args.eval_batch_size,
                "evaluate_during_training": False,  
                "evaluate_during_training_steps": self.args.evaluate_during_training_steps,
                "fp16": self.args.fp16,
                "data_file_path": self.args.data_file_path,
                "partition_file_path": self.args.partition_file_path,
                "partition_method": self.args.partition_method,
                "dataset": self.args.dataset,
                "output_dir": self.args.output_dir,
                "is_debug_mode": self.args.is_debug_mode,
                "fedprox_mu": self.args.fedprox_mu,
                "cache_dir": self.args.cache_dir,
                "process_count": 1,
            }
        )
        self.model_args.config["num_labels"] = self.num_labels

    def init_model(self, is_server=False):
        if self.args.model_type == "t5":
            from transformers import T5ForConditionalGeneration, T5Tokenizer
            self.model = T5ForConditionalGeneration.from_pretrained(self.args.model_name)
            self.tokenizer = T5Tokenizer.from_pretrained(self.args.model_name)
            self.tokenizer.padding_side = "left"
        elif self.args.model_type == "llama3.2":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_path = os.path.join(self.args.model_root_dir, self.args.model_name)
            if is_server:
                self.logger.debug("load model")
                self.model = AutoModelForCausalLM.from_pretrained(model_path)
            self.logger.debug("load tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
            
            self.tokenizer.pad_token = '<|finetune_right_pad_id|>'
            self.tokenizer.padding_side = 'left'
            self.logger.debug("load is done")
        elif self.args.model_type == "gemma2":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            model_path = os.path.join(self.args.model_root_dir, self.args.model_name)
            if is_server:
                self.logger.debug("load model")
                self.model = AutoModelForCausalLM.from_pretrained(model_path)
            self.logger.debug("load tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
            
            self.tokenizer.pad_token = '<pad>'
            self.tokenizer.padding_side = 'left'
            self.logger.debug("load is done")
        else:
            self.model_config, self.model, self.tokenizer = create_model_o( 
                self.model_args, formulation="classification", adapter=False)

    def init_lora_model(self, target_modules):
        self.logger.info(f"FFT model: {self.model}")

        self.logger.info(f"target modules: {target_modules}")

        lora_config = LoraConfig(
            r = self.args.lora_rank,

            lora_alpha = self.args.lora_alpha,
            
            target_modules = target_modules,

            lora_dropout = 0.05,
            bias = "none"
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.logger.info(f"PEFT model: {self.model}")
        
        self.model.print_trainable_parameters()

    def get_trainable_parameters_number(self, model):
        """
        Get the number of trainable parameters and total parameters in the model.
        """
        trainable_params = 0
        all_params = 0
        for _, param in model.named_parameters():
            num_params = param.numel()
            
            if num_params == 0 and hasattr(param, "ds_numel"):
                num_params = param.ds_numel

            all_params += num_params
            if param.requires_grad:
                trainable_params += num_params
        return trainable_params, all_params

    def get_trainable_parameters_bytes_count(self, model):
        """
        Get how many bytes that the trainable parameters occupy
        """
        byte_count = 0
        for _, param in model.named_parameters():
            if param.requires_grad:
                byte_count += param.numel() * param.element_size()
        return byte_count
    
    def print_model_grad_requirements(self, model):
        for name, params in model.named_parameters():
            print(name, params.requires_grad)

    def get_lora_parameters(self, model, selected_modules, device):
        """
            get lora parameters from model
            
            selected_modules: dict, key is layer_index, 
            value is list of module name (e.g., attention.self.query, attention.self.key)
        
        Returns:
            lora_parameters (dict[dict[list[tensor]]]): # layer_index, matrix, [lora_A, lora_B]
        """

        lora_parameters = {}
        for layer_index, modules in selected_modules.items():
            
            if self.args.model_type == "t5":
                
                encoder_layer = get_object_attr(model, f"encoder.block.{layer_index}")
                
                decoder_layer = get_object_attr(model, f"decoder.block.{layer_index}")
                lora_layer_parameters = {}
                for lora_ft_part in modules:
                    lora_param = [
                        get_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_A.default.weight").clone().detach().to(device),
                        get_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight").clone().detach().to(device),
                        get_object_attr(decoder_layer, f"layer.0.{lora_ft_part}.lora_A.default.weight").clone().detach().to(device),
                        get_object_attr(decoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight").clone().detach().to(device)
                    ]
                    lora_layer_parameters[lora_ft_part] = lora_param
                lora_parameters[layer_index] = lora_layer_parameters
                continue
            if self.args.model_type == "distilbert":
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.transformer.layer.{layer_index}")
            elif self.args.model_type in ['bert', 'roberta']:
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.encoder.layer.{layer_index}")
            elif self.args.model_type in ["llama3.2", "gemma2"]:
                layer = get_object_attr(model, f"base_model.model.model.layers.{layer_index}")
            
            lora_layer_parameters = {}
            for lora_ft_part in modules:
                lora_param = [
                    get_object_attr(layer, f"{lora_ft_part}.lora_A.default.weight").clone().detach().to(device),
                    get_object_attr(layer, f"{lora_ft_part}.lora_B.default.weight").clone().detach().to(device),
                ]
                lora_layer_parameters[lora_ft_part] = lora_param
            lora_parameters[layer_index] = lora_layer_parameters
            
        return lora_parameters

    def put_lora_parameters(self, lora_parameters, model, selected_modules):
        """
            Apply lora parameters to the model
            
            selected_modules: dict, key is layer_index, 
            value is list of module name (e.g., attention.self.query, attention.self.key)
        """

        for layer_index, modules in selected_modules.items():
            
            if self.args.model_type == "t5":
                
                encoder_layer = get_object_attr(model, f"encoder.block.{layer_index}")
                
                decoder_layer = get_object_attr(model, f"decoder.block.{layer_index}")
                for lora_ft_part in modules:
                    lora_param = lora_parameters[layer_index][lora_ft_part]
                    
                    lora_A_weight = torch.nn.Parameter(lora_param[0].clone().detach())
                    set_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_A.default.weight", lora_A_weight)
                    
                    lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                    set_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight", lora_B_weight)
                    
                    lora_A_weight = torch.nn.Parameter(lora_param[0].clone().detach())
                    set_object_attr(decoder_layer, f"layer.0.{lora_ft_part}.lora_A.default.weight", lora_A_weight)

                    lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                    set_object_attr(decoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight", lora_B_weight)
                continue
            
            if self.args.model_type == "distilbert":
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.transformer.layer.{layer_index}")
            elif self.args.model_type in ['bert', 'roberta']:
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.encoder.layer.{layer_index}")
            elif self.args.model_type in ["llama3.2", "gemma2"]:
                layer = get_object_attr(model, f"base_model.model.model.layers.{layer_index}")
                
            for module in modules:
                lora_param = lora_parameters[layer_index][module]
                lora_A_weight = torch.nn.Parameter(lora_param[0].clone().detach())
                lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                set_object_attr(layer, f"{module}.lora_A.default.weight", lora_A_weight)
                set_object_attr(layer, f"{module}.lora_B.default.weight", lora_B_weight)

    def get_optimizer(self, model):
        if self.args.optimizer == "sgd":
            optimizer = torch.optim.SGD(
                model.parameters(), 
                lr=self.args.lr, 
                momentum=self.args.momentum
            )
        elif self.args.optimizer == "adam":
            
            optimizer = torch.optim.Adam(
                model.parameters(), 
                lr=self.args.lr,
                weight_decay=0.01,
                amsgrad=True
            )
        else:
            raise ValueError

        return optimizer

    def get_loss_function(self):
        return CrossEntropyLoss()

    def print_trainable_model_parts(self, model, prefix:str=""):
        indices = set()
        if self.args.model_type in ["bert", "roberta"]:
            pattern = r"layer\.(\d+)"
        elif self.args.model_type == "llama3.2":
            pattern = r"layers\.(\d+)"
        elif self.args.model_type == "gemma2":
            pattern = r"layers\.(\d+)"
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.logger.debug(f"{prefix}{name}, {param.requires_grad}")
                bertlayer_index = int(re.search(pattern, name).group(1))
                indices.add(bertlayer_index)

        self.logger.info(f"trainable layer indices {indices}")

    def lora_ft_selected_layers(self, selected_layer_indices, model):
        """
            selected_layer_indices: list of layer indices (e.g., [0, 1, 2])
        """
        
        layer_indices = "|".join([
            str(index)for index in selected_layer_indices
        ])
        layer_parts = "|".join([
            re.escape(lora_ft_part) for lora_ft_part in self.args.lora_ft_parts
        ])
        target_modules = fr".*\.({layer_indices})\.({layer_parts})\.(lora_A|lora_B).*"
        self.logger.info(f"target modules: {target_modules}")

        for name, param in model.named_parameters():

            if re.match(target_modules, name):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def lora_ft_selected_matrices(self, selected_modules, model):
        """
            selected_modules: dict, key is layer_index, 
            value is list of module name (e.g., attention.self.query, attention.self.key)
        """
        target_modules = "|".join([
            re.escape(f"{layer_index}.{module_name}") 
            for layer_index in selected_modules.keys()
            for module_name in selected_modules[layer_index]
        ])
        target_modules = fr".*\.({target_modules})\.(lora_A|lora_B).*"
        self.logger.info(f"selected modules: {selected_modules}")

        for name, param in model.named_parameters():

            if re.match(target_modules, name):
                param.requires_grad = True
            else:
                param.requires_grad = False

class Timer:
    def __init__(self, name="timer", start=.0):
        self.name = name
        self.value = start

    def add(self, interval):
        self.value += interval

    def get(self):
        return self.value

    def reset(self):
        self.value = .0

    def __str__(self) -> str:
        return f"[{self.name}] {self.value}"

class Annimator:
    def __init__(self, labels) -> None:
        self.data_list = []
        self.round_list = []
        self.labels = labels
        self.save_path = f"ep-{utils.get_datetime_str()}.jpg"

    def add(self, data, round):
        self.data_list.append(data)
        self.round_list.append(round)
        plt.figure()
        for index, label in enumerate(self.labels):
            plt.plot(self.round_list, [data[index] for data in self.data_list], label=label)
        plt.xlabel('Round')
        plt.ylabel("Acc/EP")
        plt.legend()
        plt.savefig(self.save_path)
        plt.close()

class Watcher:
    def __init__(self, model_1, logger, writter, args) -> None:
        model_1 = deepcopy(model_1)
        self.logger = logger
        self.writter = writter
        self.args = args

        self.init_device()

        self.data = {}
        
        if self.args.use_lora:
            self.ft_name = []
            for lora_ft_part in self.args.lora_ft_parts:
                self.ft_name.append(lora_ft_part)
                self.ft_name.append(f"{lora_ft_part}.lora_A")
                self.ft_name.append(f"{lora_ft_part}.lora_B")

            if self.args.model_type == "bert":
                length = len(model_1.base_model.model.bert.encoder.layer)
            elif self.args.model_type == "roberta":
                length = len(model_1.base_model.model.roberta.encoder.layer)
            elif self.args.model_type == "distilbert":
                length = len(model_1.base_model.model.distilbert.transformer.layer)
            elif self.args.model_type == "llama3.2":
                length = len(model_1.base_model.model.model.layers)
            else:
                raise ValueError

            for layer_index in range(length):
                matrix_dict = {}
                for matrix_name in self.ft_name:
                    matrix_dict[matrix_name] = deque(maxlen=self.args.ep_max_len)
                self.data[layer_index] = matrix_dict
            print("self.data", self.data)

        else:
            self.ft_name = ["attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense"]
            for bertlayer_index in range(len(model_1.bert.encoder.layer)):
                matrix_dict = {}
                for matrix_name in self.ft_name:
                    matrix_dict[matrix_name] = deque(maxlen=self.args.ep_max_len)
                self.data.append(matrix_dict)

        self.extract_matrix_from_model(model_1)

    def init_device(self):
        if torch.cuda.is_available() and self.args.watcher_save_device != -1:
            self.device = torch.device(f"cuda:{self.args.watcher_save_device}")
        else:
            self.device = torch.device("cpu")

    def extract_matrix_from_model(self, model):
        self.logger.info(f"cache length: {len(self.data[0][self.args.lora_ft_parts[0]])}")

        if self.args.use_lora:
            for name, params in model.named_parameters():
                
                if not params.requires_grad:
                    continue
                
                if "lora" in name:
                    
                    if self.args.model_type == "llama3.2":
                        pattern = r"layers\.(\d+)"
                    else:
                        pattern = r"layer\.(\d+)"
                    bertlayer_index = int(re.search(pattern, name).group(1))

                    if self.args.model_type == "distilbert":
                        pattern = r'([^.]+\.[^.]+\.lora_[^.]+)'
                        matrix_name = re.search(pattern, name).group(0)
                    elif self.args.model_type == "llama3.2":
                        
                        pattern = r'([^.]+\.[^.]+\.lora_[^.]+)'
                        matrix_name = re.search(pattern, name).group(0)
                    else:
                        pattern = r'([^.]+\.[^.]+\.[^.]+\.lora_[^.]+)'
                        matrix_name = re.search(pattern, name).group(0)

                    self.data[bertlayer_index][matrix_name].append(deepcopy(params)/self.args.lr)
                    
                    if "lora_B" in name:
                        key_name = ".".join(matrix_name.split(".")[:-1])
                        lora_A = self.data[bertlayer_index][f"{key_name}.lora_A"]
                        lora_A = lora_A[-1]
                        
                        lora_B = self.data[bertlayer_index][f"{key_name}.lora_B"]
                        lora_B = lora_B[-1]
                        
                        product = torch.mm(lora_B, lora_A).to(self.device)

                        self.data[bertlayer_index][key_name].append(product)
        else:
            for name, params in model.named_parameters():
                
                if any([True for matrix_name in self.ft_name if f"{matrix_name}.weight" in name]):
                    
                    pattern = r"layer\.(\d+)"
                    bertlayer_index = int(re.search(pattern, name).group(1))

                    matrix_name = name.split(".")[-2]

                    self.data[bertlayer_index][matrix_name].append(params.detach().clone().to(self.save_device))

    def extract_matrix_from_list(self, global_lora=None, layer_lora_ft_part_w_list=None):
        
        if global_lora is not None:
            self.logger.info(f"cache length: {len(self.data[0][self.args.lora_ft_parts[0]+'.lora_A'])}")
            for layer_index in global_lora:
                for lora_ft_part in global_lora[layer_index]:
                    self.data[layer_index][lora_ft_part+".lora_A"].append(global_lora[layer_index][lora_ft_part][0].clone().detach()/self.args.lr)
                    self.data[layer_index][lora_ft_part+".lora_B"].append(global_lora[layer_index][lora_ft_part][1].clone().detach()/self.args.lr)
        elif layer_lora_ft_part_w_list is not None:
            self.logger.info(f"cache length: {len(self.data[0][self.args.lora_ft_parts[0]])}")
            for layer_index in layer_lora_ft_part_w_list:
                for lora_ft_part in layer_lora_ft_part_w_list[layer_index]:
                    self.data[layer_index][lora_ft_part].append(layer_lora_ft_part_w_list[layer_index][lora_ft_part].to(self.save_device)/self.args.lr)
        else:
            raise ValueError

    def watch(self, selected_modules, global_lora=None, layer_lora_ft_part_w_list=None):
        self.extract_matrix_from_list(global_lora, layer_lora_ft_part_w_list)
        return self.log_effective_perturbation(selected_modules)

    def log_effective_perturbation(self, selected_modules):

        ret = {}
        
        for layer_index in selected_modules.keys():
            layer_result = {}

            if self.args.use_lora:
                
                for lora_ft_part in selected_modules[layer_index]:
                    sum_L2, L2_sum, ep = self.get_effective_perturbation(layer_index, lora_ft_part)
                    layer_result[lora_ft_part] = {
                        "sum_L2":sum_L2.item(), 
                        "L2_sum":L2_sum.item(), 
                        "ep":ep.item(),
                    }

            else:
                ep.append(self.get_effective_perturbation(self.data[layer_index]['query']).item())
                ep.append(self.get_effective_perturbation(self.data[layer_index]['key']).item())
                ep.append(self.get_effective_perturbation(self.data[layer_index]['value']).item())

            ret[layer_index] = layer_result

        return ret

    def get_effective_perturbation(self, layer_index, lora_ft_part):
        if len(self.data[layer_index][lora_ft_part]) > 1:
            matrix_list = self.data[layer_index][lora_ft_part]
        else:

            matrix_list = [
                torch.mm(self.data[layer_index][lora_ft_part+".lora_B"][0], self.data[layer_index][lora_ft_part+".lora_A"][0]),
                torch.mm(self.data[layer_index][lora_ft_part+".lora_B"][-1], self.data[layer_index][lora_ft_part+".lora_A"][-1]),
            ]

        matrix_list[0] = matrix_list[0].to(matrix_list[-1].device)

        sum_L2 = torch.norm(matrix_list[-1] - matrix_list[0])
        L2_sum = torch.tensor(0)
        ep = torch.tensor(0)

        return sum_L2 / self.args.ep_max_len, L2_sum / self.args.ep_max_len, ep

    def get_attr(self, object, attr):
        for a in attr.split("."):
            object = getattr(object, a)
        return object

    def rate_of_matrix_change(self, matrix_1, matrix_2):

        return torch.norm(matrix_1-matrix_2, p=1)

    def tensorboard_logger(self, writter, round, train_acc, ep_ret):
        labels = ["sum_L2", "L2_sum", "ep"]
        for label in labels:
            data = {"train_acc" : train_acc}

            for layer_index in ep_ret:
                if self.args.use_lora:
                    for lora_ft_part in ep_ret[layer_index]:
                        data[f"{layer_index}_{lora_ft_part}"] = ep_ret[layer_index][lora_ft_part][label]
                else:
                    data[f"{layer_index}_query"] = ep_ret[layer_index][0]
                    data[f"{layer_index}_key"] = ep_ret[layer_index][1]
                    data[f"{layer_index}_value"] = ep_ret[layer_index][2]
            writter.add_scalars(f"{label}", data, round)
            
            data = {"train_acc" : train_acc}
            for layer_index in ep_ret:
                if self.args.use_lora:
                    data[f"{layer_index}"] = 0
                    for lora_ft_part in ep_ret[layer_index]:
                        data[f"{layer_index}"] += ep_ret[layer_index][lora_ft_part][label]
                    data[f"{layer_index}"] /= len(ep_ret[layer_index])
            writter.add_scalars(f"{label}_avg", data, round)
    
class ReconfigOnPlateau:
    def __init__(self, logger, patience=10, factor=0.05, cooldown=-1) -> None:
        self.logger = logger
        self.patience = patience
        self.factor = factor

        self.cooldown = cooldown
        self.last_update_round = 0
        
        self.baseline_metric = None
        self.baseline_round = None
        self.best_metric = None

    def step(self, metric, round):
        """
            等待patience个周期, 如果最优test_acc相比于初始test_acc没有超过factor%的提升, 则重新配置
        """
        flag = False
        if self.baseline_metric is None:
            self.baseline_metric = metric
            self.baseline_round = round
            self.best_metric = metric
        else:
            self.logger.info(f"scheduler is checking metric with {metric} in {round}")
            
            if metric > self.best_metric:
                self.logger.info(f"update best_metric from {self.best_metric} to {metric}")
                self.best_metric = metric

            if (round - self.baseline_round >= self.patience) and (round - self.last_update_round >= self.cooldown):
                self.logger.info("schedulter runs out of patience")
                
                if self.best_metric < self.baseline_metric * (1+self.factor):
                    
                    flag = True
                    self.last_update_round = round
                    self.logger.info(f"scheduler meets plateau, as {self.best_metric}/{self.baseline_metric}={self.best_metric/self.baseline_metric}")
                else:
                    self.logger.info(f"scheduler doesn't meet plateau, as {self.best_metric}/{self.baseline_metric}={self.best_metric/self.baseline_metric}")

                self.baseline_metric = metric
                self.baseline_round = round
                self.best_metric = metric
            else:
                self.logger.info("schedulter still has patience")

        return flag

class LayerStatus(Enum):
    Freeze = auto()
    Unfreeze = auto()

class Item:
    def __init__(self, layer_index, args):
        self.args = args
        self.layer_index = layer_index

        self.round = -1
        self.last_freezing_round = 0
        self.status = LayerStatus.Unfreeze
        self.ep = 0

        self.freezing_period = self.args.ep_freezing_period
        
    def forward(self, ep_ret:float, round):
        self.round = round

        if self.status == LayerStatus.Freeze:
            if self.round - self.last_freezing_round >= self.freezing_period:
                self.status = LayerStatus.Unfreeze

        elif self.status == LayerStatus.Unfreeze:

            if self.get_ep(ep_ret) < self.args.ep_threshold:
                self.status = LayerStatus.Freeze
                self.last_freezing_round = self.round
                
                self.freezing_period += 1
            
            else:
                self.freezing_period = max(1, self.freezing_period/2)
        else:
            raise ValueError
        
    def is_freezing(self):
        return self.status == LayerStatus.Freeze

    def get_ep(self, ep_ret):
        pass

class Matrix(Item):
    def __init__(self, layer_index, matrix_name, args):
        super().__init__(layer_index, args)
        self.matrix_name = matrix_name

    def get_ep(self, ep_ret):
        label = "sum_L2"
        sum_L2 = ep_ret[self.layer_index][self.matrix_name][label]
        self.ep = sum_L2
        return sum_L2

class Layer(Item):
    def __init__(self, layer_index, args):
        super().__init__(layer_index, args)

    def get_ep(self, ep_ret):
        label = "sum_L2"
        sum_L2_avg = 0
        for lora_ft_part in self.args.lora_ft_parts:
            sum_L2_avg += ep_ret[self.layer_index][lora_ft_part][label]
        sum_L2_avg /= len(self.args.lora_ft_parts)
        self.ep = sum_L2_avg
        return sum_L2_avg

class DepthAdapter:
    def __init__(self, logger, args, layer_number) -> None:
        self.args = args
        self.round = -1
        self.logger = logger
        
        self.layer_number = layer_number
        self.manager = mp.Manager()
        
        if self.args.lora_ft_granularity == "layer":
            self.last_selected_layer_indices = None
            self.init_layers()
        elif self.args.lora_ft_granularity == "matrix":
            self.last_selected_matrices = None
            self.init_matrices()
        else:
            raise ValueError

        self.warmup_period = self.args.ep_warmup_period

    def init_layers(self):
        self.layers = []
        for layer_index in range(self.layer_number):
            self.layers.append(Layer(layer_index, self.args))

    def init_matrices(self):
        self.matrices = {}
        for layer_index in range(self.layer_number):
            layer_matrices = {}
            for lora_ft_part in self.args.lora_ft_parts:
                layer_matrices[lora_ft_part] = Matrix(layer_index, lora_ft_part, self.args)
            self.matrices[layer_index] = layer_matrices

    def forward(self, ep_ret):
        if self.args.lora_ft_granularity == "layer":
            selected_layer_indices = self.layer_forward(ep_ret)
            selected_modules = self.manager.dict()
            for layer_index in selected_layer_indices:
                layer = []
                for lora_ft_part in self.args.lora_ft_parts:
                    layer.append(lora_ft_part)
                selected_modules[layer_index] = layer
            return selected_modules
        elif self.args.lora_ft_granularity == "matrix":
            return self.matrix_forward(ep_ret)
        else:
            raise ValueError

    def layer_forward(self, ep_ret):
        self.round += 1

        self.print_status()
        
        if ep_ret is None or self.round < self.warmup_period:
            
            selected_layer_indices = list(range(self.layer_number))
        else:
            selected_layer_indices = []
            for layer_index, layer in enumerate(self.layers):
                layer.forward(ep_ret, self.round)
                if not layer.is_freezing():
                    selected_layer_indices.append(layer_index)

        self.print_status()

        self.logger.info(f"depth adapter: {selected_layer_indices}")
        if len(selected_layer_indices) == 0:
            selected_layer_indices = self.selected_layer_indices
        self.last_selected_layer_indices = selected_layer_indices

        return selected_layer_indices

    def matrix_forward(self, ep_ret):
        self.round += 1

        self.print_status()

        selected_matrices = self.manager.dict()
        if ep_ret is None or self.round < self.warmup_period:
            
            for layer_index in range(self.layer_number):
                layers = []
                for lora_ft_part in self.args.lora_ft_parts:
                    layers.append(lora_ft_part)
                if len(layers) != 0:
                    selected_matrices[layer_index] = layers
        else:
            for layer_index, layer_matrices in self.matrices.items():
                layers = []
                for lora_ft_part, matrix in layer_matrices.items():
                    matrix.forward(ep_ret, self.round)
                    if not matrix.is_freezing():
                        layers.append(lora_ft_part)
                if len(layers) != 0:
                    selected_matrices[layer_index] = layers

        self.print_status()

        self.logger.info(f"depth adapter: {selected_matrices}")
        if len(selected_matrices) == 0:
            selected_matrices = self.last_selected_matrices
        self.last_selected_matrices = selected_matrices

        return selected_matrices

    def print_status(self):
        msg = f"round: {self.round}\n"
        if self.args.lora_ft_granularity == "layer":
            for layer_index, layer in enumerate(self.layers):
                msg += f"{layer_index}status: {layer.status}, last_freezing_round: {layer.last_freezing_round} freezing_period: {layer.freezing_period}, ep: {layer.ep}\n"
        elif self.args.lora_ft_granularity == "matrix":
            for layer_index, matrices in self.matrices.items():
                for module_name, matrix in matrices.items():
                    msg += f"{layer_index} {module_name}\tstatus: {matrix.status},\tlast_freezing_round: {matrix.last_freezing_round},\tfreezing_period: {matrix.freezing_period}\tep: {matrix.ep}\n"
        self.logger.info(msg)
