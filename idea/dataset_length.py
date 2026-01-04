import os
import numpy as np

from torch.utils.data import DataLoader
from datasets import load_dataset, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = os.path.join("/home/whr/hust_2/llm/model", "Llama-3.2-3B-Instruct")

model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
tokenizer.pad_token = '<|finetune_right_pad_id|>'
tokenizer.padding_side = 'left'

dataset_root_dir = "/home/whr/hust_2/llm/dataset"

dataset_path = os.path.join(dataset_root_dir, "SQuAD2.0")
raw_path = os.path.join(dataset_path, "train_validation_cleaned.json")
raw_path = os.path.join(dataset_path, "train.csv")
dataset = Dataset.from_csv(raw_path)

length_list = []
for sample in dataset:
    text = sample['context'] + ' ' + sample['question']
    if len(sample['answers']) > 0:
        text += ' ' + sample['answers'][0]
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    length_list.append(inputs.input_ids.shape[1])
length_list = np.array(length_list)

print(length_list.mean(), np.percentile(length_list, 90), np.percentile(length_list, 95), np.percentile(length_list, 99))

dataset_path = os.path.join(dataset_root_dir, "samsum/data")
raw_path = os.path.join(dataset_path, "train.json")
dataset = Dataset.from_json(raw_path)
print(dataset)

length_list = []
for sample in dataset:
    text = sample['dialogue'] + ' ' + sample['summary']
    inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)
    length_list.append(inputs.input_ids.shape[1])

length_list = np.array(length_list)

print(length_list.mean(), np.percentile(length_list, 90), np.percentile(length_list, 95), np.percentile(length_list, 99))
