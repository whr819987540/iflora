import os
import sys
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
import torch
import math
import threading
import h5py
import pynvml
import multiprocessing as mp
import re
import itertools
import psutil
import time

from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from rouge_score import rouge_scorer
from copy import deepcopy
from tqdm import tqdm
from transformers import GenerationConfig
from peft import PeftModel

from data_manager.text_classification_data_manager import TextClassificationDataManager
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor
from idea.base import Base
from idea.Fed import FedAvg, FedSVD, FedexLora
from idea.evaluator import Evaluator
from idea.base_client import ClientBase, lora_train_client

def init_device(gpu_id):
    if torch.cuda.is_available() and gpu_id != -1:
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")
    
    return device

def compute_rouge(preds, labels):
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = {'rouge1': 0, 'rouge2': 0, 'rougeL': 0}
    for pred, label in zip(preds, labels):
        score = scorer.score(label, pred)
        for key in scores:
            scores[key] += score[key].fmeasure
    for key in scores:
        scores[key] /= len(preds)
    return scores

def lora_gpt2_cnn_dailymail_evaluate_single_gpu(gpu_id, model, tokenizer, validation_dataset, start_index, end_index, logger, output_dict, args):
    
    model.eval()
    total_val_loss = 0
    preds = []
    references = []
    device = init_device(gpu_id)
    prefix = "summarize: "
    with torch.no_grad():
        for i in range(start_index, end_index, args.eval_batch_size):
            logger.info(f"eval on GPU {gpu_id}: {i} / {len(validation_dataset)}")
            batch = validation_dataset[i:i+args.eval_batch_size]
            inputs = [ prefix + article for article in batch['article']]
            inputs = tokenizer(
                batch['article'], return_tensors='pt',
                truncation=True, padding='max_length', max_length=args.max_seq_length
            )
            labels = tokenizer(batch['highlights'], return_tensors='pt',
                truncation=True, padding='max_length', max_length=args.max_seq_length
            )['input_ids']
            
            labels[labels == tokenizer.pad_token_id] = -100
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                labels=labels
            )
            val_loss = outputs.loss
            total_val_loss += val_loss.item()

            max_new_tokens = 10  
            pred_ids = model.model.generate(
                inputs.input_ids,
                
                max_length=inputs.input_ids.shape[1] + max_new_tokens,
                do_sample=args.eval_do_sample, num_return_sequences=args.eval_num_return_sequences,
                num_beams=args.eval_num_beams,
                early_stopping=True,
                
            )
            pred_str = tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            labels[labels == -100] = tokenizer.pad_token_id
            label_str = tokenizer.batch_decode(labels, skip_special_tokens=True)

            preds.extend(pred_str)
            references.extend(label_str)

    output_dict[gpu_id] = {
        "total_val_loss": total_val_loss,
        "preds": preds,
        "references": references
    }

def lora_gpt2_cnn_dailymail_evaluate_multi_gpu(models, tokenizer, validation_dataset, epoch, logger, writter, gpu_ids, args):
    processes = []
    manager = mp.Manager()
    output_dict = manager.dict()
    chunk_size = len(validation_dataset) // len(gpu_ids)
    print(output_dict)

    for idx, gpu_id in enumerate(gpu_ids):
        start_index = idx * chunk_size
        end_index = start_index + chunk_size if idx != len(gpu_ids) - 1 else len(validation_dataset)

        p = mp.Process(target=lora_gpt2_cnn_dailymail_evaluate_single_gpu, args=(
            gpu_id, models[idx], tokenizer, 
            validation_dataset, start_index, end_index, 
            logger, output_dict, args
        ))

        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    try:
        total_val_loss = sum([output_dict[gpu_id]["total_val_loss"] for gpu_id in gpu_ids]) / len(gpu_ids)
        avg_val_loss = total_val_loss / len(validation_dataset)
        preds = sum([output_dict[gpu_id]["preds"] for gpu_id in gpu_ids], [])
        references = sum([output_dict[gpu_id]["references"] for gpu_id in gpu_ids], [])
        rouge_scores = compute_rouge(preds, references)
        logger.info(f"{preds[1]}")
        logger.info(f"{references[1]}")
        logger.info(f"Epoch {epoch + 1} Average Validation Loss: {avg_val_loss}")
        logger.info(f"Epoch {epoch + 1} ROUGE Scores: {rouge_scores}")
        writter.add_scalar(f"validation_loss", avg_val_loss, epoch)
        writter.add_scalars(f"rouge", rouge_scores, epoch)
    except Exception as e:
        logger.error(f"Error while aggregating results: {e}")
    finally:
        manager.shutdown()

def lora_tarin_wrapper(args):
    args, client, model, gpu_id, output_dict = args
    local_model = deepcopy(model)
    client, local_model, metrics = lora_train_client(client, local_model, gpu_id)
    output_dict[client.rank] = {
        "local_model": local_model,
        "metrics": metrics,
        "client": client,
    }

def test_single_process_wrapper(args):
    
    result = test_single_process(args)
    torch.cuda.empty_cache()
    return result
    
def test_single_process(args):
    evaluate_handler = {
        "bert": evaluate_classification_task,
        "roberta": evaluate_classification_task,
        "distilbert": evaluate_classification_task,
        
        "20news": evaluate_classification_task,
        "squad2.0": evaluate_squad,
        "wmt": evaluate_wmt,
        "gigaword": evaluate_gigaword,
        "samsum": evaluate_samsum
    }
    
    result = evaluate_handler[args[-1].dataset](args)
    return result

def evaluate_classification_task(args):
    gpu_id, model, tokenizer, test_dataloader, start_index, end_index, num_labels, logger, output_dict, args = args
    
    eval_device = torch.device(f"cuda:{gpu_id}")
    model.to(eval_device)
    model.eval()

    metrics = {
        'test_correct': 0,
        'test_loss': 0,
        'test_total': 0
    }

    loss_fct = CrossEntropyLoss()
    with torch.no_grad():
        import itertools
        for batch_idx, batch in enumerate(itertools.islice(test_dataloader, start_index, end_index), start=start_index):
            logger.info(f"{gpu_id}, {start_index} and {end_index}, {batch_idx}")

            x = batch[1].to(eval_device)
            labels = batch[4].to(eval_device)
            output = model(x)
            logits = output[0] 
            
            loss = loss_fct(logits.view(-1, num_labels), labels.view(-1))

            _, predicted = torch.max(logits, -1)
            correct = predicted.eq(labels).sum()

            metrics['test_correct'] += correct.item()
            metrics['test_loss'] += loss.item() * labels.size(0)
            metrics['test_total'] += labels.size(0)
    output_dict[gpu_id] = metrics
    
    return metrics

def extract_text_from_output(output_text, model_type):
    if model_type == "llama3.2":
        
        pattern = r"(.*?)<\|eot_id\|>"
    elif model_type == "gemma2":
        pattern = r"(.*?)<end_of_turn>"
    else:
        raise ValueError
    match = re.search(pattern, output_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    else:
        return output_text

def forward(model, eval_device, sampling_params, tokenizer, batch, batch_size):
    try:
        output_texts = []
        for i in range(batch['input_ids'].shape[0] // batch_size):
            start_index = i*batch_size
            end_index = min((i+1)*batch_size, batch['input_ids'].shape[0])
            outputs = model.generate(
                input_ids=batch['input_ids'][start_index:end_index].to(eval_device),
                attention_mask=batch['attention_mask'][start_index:end_index].to(eval_device),
                generation_config=sampling_params,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id = tokenizer.eos_token_id,
            )
            output_texts.extend(tokenizer.batch_decode(outputs[:, batch['input_ids'].shape[1]:]))
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    return output_texts

def evaluate_squad(args):
    
    eval_device, model, tokenizer, answers, test_dataloader, start_index, end_index, logger, output_dict, args = args

    evaluator = Evaluator()
    model.to(eval_device)
    model.eval()
    
    sampling_params = GenerationConfig(
        temperature=0.2,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        max_new_tokens=50,
    )
    em_list, f1_list = [], []
    
    for batch_index, batch in enumerate(itertools.islice(test_dataloader, start_index, end_index), start=start_index):
        batch_size = batch['input_ids'].shape[0]
        if batch_index % 10 == 0:
            logger.info(f"{batch_index}/{end_index}")

        outputs = model.generate(
                input_ids=batch['input_ids'].to(eval_device),
                attention_mask=batch['attention_mask'].to(eval_device),
                generation_config=sampling_params,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id = tokenizer.eos_token_id,
            )
        output_texts = tokenizer.batch_decode(outputs[:, batch['input_ids'].shape[1]:])

        batch_answers = []
        for i, output_text in enumerate(output_texts):
            answer_list = answers[batch_index * args.eval_batch_size + i]
            answer_list = set(answer_list)
            batch_answers.append(answer_list)
            
            output_text = extract_text_from_output(output_text, args.model_type).lower()
            
            max_em, max_f1 = 0, 0
            for answer in answer_list:
                
                answer = answer.lower()
                em = evaluator.get_em([output_text], [answer])['exact_match']
                f1 = evaluator.get_f1([output_text], [answer])
                max_em = max(max_em, em)
                max_f1 = max(max_f1, f1)
            em_list.append(max_em)
            f1_list.append(max_f1)

        if (batch_index-start_index) % 10 == 0:
            logger.debug(f"{eval_device.index}, {start_index} {batch_index} {end_index}")
            logger.debug([[extract_text_from_output(output_text, args.model_type).lower(), answer] for output_text, answer in zip(output_texts, batch_answers)])
    
    logger.debug(f"EM: {sum(em_list) / len(em_list)}, F1: {sum(f1_list) / len(f1_list)}")
    metrics = {
        "test_em": sum(em_list) / len(em_list),
        "test_f1": sum(f1_list) / len(f1_list),
        "test_total": len(em_list),
    }
    output_dict[str(eval_device.index)] = metrics
    
    return metrics

def evaluate_gigaword(args):
    eval_device, model, tokenizer, test_dataloader, start_index, end_index, logger, output_dict, args = args
    model.to(eval_device)
    model.eval()
    
    sampling_params = GenerationConfig(
        do_sample=False,
        max_new_tokens=256,
        
        num_beams=1,
        early_stopping=True,
    )
    prediction_list = []
    
    for batch_index, batch in enumerate(itertools.islice(test_dataloader, start_index, end_index), start=start_index):
        outputs = model.generate(
            input_ids=batch['input_ids'].to(eval_device),
            attention_mask=batch['attention_mask'].to(eval_device),
            generation_config=sampling_params,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id,
        )
        output_texts = tokenizer.batch_decode(outputs[:, batch['input_ids'].shape[1]:])

        for i, output_text in enumerate(output_texts):
            
            output_text = extract_text_from_output(output_text, args.model_type).lower()
            prediction_list.append(output_text)
            
        if (batch_index-start_index) % 10 == 0:
            print(f"{eval_device.index}, {start_index} {batch_index} {end_index}")
    
    metrics = {
        "prediction_list": prediction_list,
    }
    output_dict[str(eval_device.index)] = metrics
    
    return metrics

def evaluate_samsum(args):
    eval_device, model, sampling_params, tokenizer, test_dataloader, start_index, end_index, logger, output_dict, args = args
    model.to(eval_device)
    model.eval()

    prediction_list = []
    
    for batch_index, batch in enumerate(itertools.islice(test_dataloader, start_index, end_index), start=start_index):
        outputs = model.generate(
            input_ids=batch['input_ids'].to(eval_device),
            attention_mask=batch['attention_mask'].to(eval_device),
            generation_config=sampling_params,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id,
        )
        output_texts = tokenizer.batch_decode(outputs[:, batch['input_ids'].shape[1]:])

        for i, output_text in enumerate(output_texts):
            
            output_text = extract_text_from_output(output_text, args.model_type).lower()
            prediction_list.append(output_text)
            
        if (batch_index-start_index) % 10 == 0:
            print(f"{eval_device.index}, {start_index} {batch_index} {end_index}")
    
    metrics = {
        "prediction_list": prediction_list,
    }
    output_dict[str(eval_device.index)] = metrics
    
    return metrics

def evaluate_wmt(args):
    eval_device, model, tokenizer, test_dataloader, start_index, end_index, logger, output_dict, args = args

    model.to(eval_device)
    model.eval()
    
    sampling_params = GenerationConfig(
        do_sample=False,
        max_new_tokens=256,
        num_beams=4,
        early_stopping=True,
    )
    prediction_list = []
    
    for batch_index, batch in enumerate(itertools.islice(test_dataloader, start_index, end_index), start=start_index):
        outputs = model.generate(
            input_ids=batch['input_ids'].to(eval_device),
            attention_mask=batch['attention_mask'].to(eval_device),
            generation_config=sampling_params,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id = tokenizer.eos_token_id,
        )
        output_texts = tokenizer.batch_decode(outputs[:, batch['input_ids'].shape[1]:])

        for i, output_text in enumerate(output_texts):
            
            output_text = extract_text_from_output(output_text, args.model_type)
            prediction_list.append(output_text)
            
        if (batch_index-start_index) % 10 == 0:
            print(f"{eval_device.index}, {start_index} {batch_index} {end_index}")
    
    metrics = {
        "prediction_list": prediction_list,
    }
    output_dict[str(eval_device.index)] = metrics
    
    return metrics

def process_chunk(chunk, local_lora_list, args, logger, device):
    chunk_lora_list = []
    for data in local_lora_list:
        chunk_data = {}
        for layer in chunk:
            chunk_data[layer] = {
                k: [v.to(device) for v in v_list] for k, v_list in data[layer].items()
            }
        chunk_lora_list.append(chunk_data)

    return FedSVD(
        chunk_lora_list, 
        args.lora_rank, 
        args.adaptive_lora_rank, 
        args.adaptive_lora_threshold,
        logger
    )

class ServerBase(Base):
    def __init__(self, args, logger, writter):
        super().__init__(args, 0, logger, writter)
        
        self.client_list = []
        self.init_model(is_server=True)
        self.init_clients()
        self.init_dataset(is_server=True)
        self.init_mp_eval()
        self.test_thread = None

    def init_mp_eval(self):
        if self.args.eval_multi_gpu:
            self.manager = mp.Manager()
            self.output_dict = self.manager.dict()

    def __del__(self):
        if self.args.eval_multi_gpu:
            self.manager.shutdown()

    def init_clients(self):
        if self.args.client_num == 0:
            with h5py.File(self.args.partition_file_path, "r", swmr=True) as partition_file:
                self.client_number = partition_file[self.args.partition_method]["n_clients"][()]
        else:
            self.client_number = self.args.client_num
        self.logger.info(f"client_number {self.client_number}")

        self.clients = {}
        self.clients_train_dataloader_start_index = {}

    def run(self):
        if self.args.use_lora:
            self.lora_run()
        else:
            self.fft_run()

    def hyper_parameter_updater(self, round=0):
        pass

    def aggregation_filter(self, train_res_list:list, best_train_acc):
        if self.args.model_type == "llama3.2":
            train_res_list = [train_res for train_res in train_res_list if not math.isnan(train_res['train_loss'])]
            return train_res_list
        else:
            return train_res_list

    def aggregate(self, global_model_sd, model_sd, factor):
        for name in model_sd.keys():
            
            if name.endswith("weight") or name.endswith("bias"):
                if name not in global_model_sd:
                    global_model_sd[name] = factor * model_sd[name]
                else:
                    global_model_sd[name] += factor * model_sd[name]
            else:
                if name not in global_model_sd:
                    global_model_sd[name] = model_sd[name]

        return global_model_sd

    def federated_reduce(self, local_lora_list, round):
        """_summary_

        Args:
            local_lora_list (list[dict[dict[list[tensor]]]]): client_index, layer_index, lora_ft_part, list of lora_a and lora_b
            round (int): round number

        Raises:
            ValueError: fedavg or fedsvd

        Returns:
            global_lora (dict[dict[list[tensor]]]): layer_index, lora_ft_part, [lora_A, lora_B]
            layer_lora_ft_part_r_list (dict[dict[int]]): layer_index, lora_ft_part, r
            layer_lora_ft_part_w_list (dict[dict[int]]): layer_index, lora_ft_part, r
        """
        
        if self.args.lora_reduce_method == "fedavg":
            global_lora, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list = FedAvg(local_lora_list, self.logger)
        elif self.args.lora_reduce_method == "fedsvd":
            svd_gpu_list = self.args.svd_gpu_list
            if not len(svd_gpu_list):
                global_lora, total_reconstruct_loss, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list = FedSVD(
                    local_lora_list, 
                    self.args.lora_rank, 
                    self.args.adaptive_lora_rank, 
                    self.args.adaptive_lora_threshold,
                    self.logger
                )
                self.writter.add_scalar("total_reconstruct_loss", total_reconstruct_loss, round)
            else:

                layer_indices = list(local_lora_list[0].keys())  
                
                self.logger.info(f"svd_gpu_list:{svd_gpu_list}")
                
                base_chunk_size = len(layer_indices) // len(svd_gpu_list)
                remainder = len(layer_indices) % len(svd_gpu_list)
                chunks = []
                start = 0
                for i in range(len(svd_gpu_list)):
                    
                    chunk_size = base_chunk_size + (1 if i < remainder else 0)
                    
                    chunk = layer_indices[start:start + chunk_size]
                    chunks.append(chunk)
                    start += chunk_size
                print(chunks)

                while True:
                    try:
                        with mp.Pool(processes=len(svd_gpu_list)) as pool:
                            results = pool.starmap(
                                process_chunk,
                                [(chunk, local_lora_list, self.args, self.logger, torch.device(f"cuda:{gpu_id}")) for chunk, gpu_id in zip(chunks, svd_gpu_list)]
                            )
                        time.sleep(1)
                        break
                    except FileNotFoundError:
                        self.logger.info("FileNotFoundError")
                        time.sleep(3)
                    except Exception as e:
                        self.logger.info(f"svd error: {e}")
                        time.sleep(3)
                
                global_lora = {}
                total_reconstruct_loss = 0
                layer_lora_ft_part_r_list = {}
                layer_lora_ft_part_w_list = {}
                for result in results:
                    chunk_global_lora, chunk_loss, chunk_r_list, chunk_w_list = result
                    global_lora.update(chunk_global_lora)
                    total_reconstruct_loss += chunk_loss
                    layer_lora_ft_part_r_list.update(chunk_r_list)
                    layer_lora_ft_part_w_list.update(chunk_w_list)
        elif self.args.lora_reduce_method == "fedexlora":
            global_lora, delta_w_res_u_v_list, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list = FedexLora(
                local_lora_list,
                self.logger
            )
            global_lora = (global_lora, delta_w_res_u_v_list)
        else:
            raise ValueError
        
        self.logger.info(f"layer_lora_ft_part_r_list {layer_lora_ft_part_r_list}")
        return global_lora, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list

    def test(self, round, copy_model, eval_device, train_acc, train_loss, total_simulated_time, eval_result_queue=None):

        result = self.test_wrapper(round, copy_model, eval_device, train_acc, train_loss, total_simulated_time)
        if eval_result_queue is not None:
            eval_result_queue.put(result)
        return result

    def test_wrapper(self, round, model, eval_device, train_acc, train_loss, total_simulated_time):
        self.logger.info(f"round:{round}")
        eval_start_time = time.time()

        if round % self.args.test_interval == 0:
            if self.args.model_type == "t5":
                models = []
                gpu_ids = []
                model.to("cpu")
                if self.test_thread is not None:
                    self.test_thread.join()
                if self.args.eval_multi_gpu:
                    gpu_ids = self.args.eval_gpu_list
                    for gpu_id in gpu_ids:
                        eval_device = init_device(gpu_id)
                        eval_model = deepcopy(model).to(eval_device)
                        models.append(eval_model)
                else:
                    num_gpus = torch.cuda.device_count()
                    gpu_id = (self.args.gpu_id + 1) % num_gpus
                    eval_device = init_device(gpu_id)
                    eval_model = deepcopy(model).to(eval_device)
                    models.append(eval_model)
                    gpu_ids.append(gpu_id)
                
                self.test_thread = threading.Thread(
                    target=lora_gpt2_cnn_dailymail_evaluate_multi_gpu, 
                    args=(models, self.tokenizer, self.test_dataset, round, self.logger, self.writter, gpu_ids, self.args)
                )
                self.test_thread.start()
            elif self.args.model_type in ["llama3.2", "gemma2"]:
                batch_number = math.ceil(self.test_sample_number / self.args.eval_batch_size)
                chunk_size = math.ceil(batch_number / len(self.args.eval_gpu_list))

                if self.args.eval_multi_gpu:
                    process_args = []
                    for idx, gpu_id in enumerate(self.args.eval_gpu_list):
                        start_index = idx * chunk_size
                        end_index = start_index + chunk_size if idx != len(self.args.eval_gpu_list) - 1 else batch_number
                        
                        if self.args.dataset == "squad2.0":
                            process_args.append((
                                torch.device(f"cuda:{gpu_id}"), model, self.tokenizer,
                                self.test_dataset['answers'], self.test_dataloader, start_index, end_index,
                                self.logger, self.output_dict, self.args
                            ))
                        elif self.args.dataset.startswith("wmt"):
                            process_args.append((
                                torch.device(f"cuda:{gpu_id}"), model, self.tokenizer,
                                self.test_dataloader, start_index, end_index,
                                self.logger, self.output_dict, self.args
                            ))
                        elif self.args.dataset == "gigaword":
                            process_args.append((
                                torch.device(f"cuda:{gpu_id}"), model, self.tokenizer,
                                self.test_dataloader, start_index, end_index,
                                self.logger, self.output_dict, self.args
                            ))
                        elif self.args.dataset == "samsum":
                            sampling_params = GenerationConfig(
                                do_sample=False,
                                max_new_tokens=128,
                                num_beams=1,
                                early_stopping=True,
                            )
                            process_args.append((
                                torch.device(f"cuda:{gpu_id}"), model, sampling_params, self.tokenizer,
                                self.test_dataloader, start_index, end_index,
                                self.logger, self.output_dict, self.args
                            ))
                    with mp.Pool(processes=len(self.args.eval_gpu_list)) as eval_pool:
                        eval_pool.map(test_single_process_wrapper, process_args)

                    if self.args.dataset == "squad2.0": 
                        print(self.output_dict)
                        used_sample_number = sum([self.output_dict[gpu_id]["test_total"] for gpu_id in self.args.eval_gpu_list])
                        test_em = sum([self.output_dict[gpu_id]["test_em"]*self.output_dict[gpu_id]["test_total"] for gpu_id in self.args.eval_gpu_list]) / used_sample_number
                        test_f1 = sum([self.output_dict[gpu_id]["test_f1"]*self.output_dict[gpu_id]["test_total"] for gpu_id in self.args.eval_gpu_list]) / used_sample_number
                    elif self.args.dataset.startswith("wmt"): 
                        prediction_list  = []
                        for gpu_id in self.args.eval_gpu_list:
                            prediction_list.extend(self.output_dict[gpu_id]["prediction_list"])
                        evaluator = Evaluator()
                        results = evaluator.get_bleu(predictions=prediction_list, references=[translation['de'] for translation in self.test_dataset['translation']])
                        test_bleu = results['bleu']
                        import json
                        json.dump(prediction_list, open("prediction_list.json", "w"), indent=4)
                    elif self.args.dataset in ["gigaword", "samsum"]: 
                        prediction_list  = []
                        for gpu_id in self.args.eval_gpu_list:
                            prediction_list.extend(self.output_dict[gpu_id]["prediction_list"])
                        evaluator = Evaluator()
                        results = evaluator.get_rouge(predictions=prediction_list, references=self.test_dataset['summaries'])
                        import json
                        json.dump(prediction_list, open("prediction_list.json", "w"), indent=4)
                else:
                    if self.args.dataset == "squad2.0":
                        result = test_single_process_wrapper((
                            eval_device, model, self.tokenizer,
                            self.test_dataset['answers'], self.test_dataloader, 0, batch_number,
                            self.logger, {}, self.args
                        ))
                        test_em, test_f1 = result['test_em'], result['test_f1']
                        
                    elif self.args.dataset.startswith("wmt"):
                        result = test_single_process_wrapper((
                            eval_device, model, self.tokenizer,
                            self.test_dataloader, 0, batch_number,
                            self.logger, {}, self.args
                        ))
                        test_bleu = result['test_bleu']
                
                eval_stop_time = time.time()
                if self.args.dataset == "squad2.0":
                    self.writter.add_scalar("test_em", test_em, round)
                    self.writter.add_scalar("test_f1", test_f1, round)
                    self.writter.add_scalar("time_to_test_em", test_em, total_simulated_time)
                    self.writter.add_scalar("time_to_test_f1", test_f1, total_simulated_time)
                    self.logger.info(f"round = {round}, test_em = {test_em}, test_f1 = {test_f1}, total_simulated_time = {total_simulated_time}, eval_time = {eval_stop_time - eval_start_time}")
                    return {"test_em": test_em, "test_f1": test_f1}
                elif self.args.dataset.startswith("wmt"):
                    self.writter.add_scalar("test_bleu", test_bleu, round)
                    self.logger.info(f"round = {round}, test_bleu = {test_bleu}, total_simulated_time = {total_simulated_time}, eval_time = {eval_stop_time - eval_start_time}")
                    return {"test_bleu": test_bleu}
                elif self.args.dataset in ["gigaword", "samsum"]:
                    for key, value in results.items():
                        self.writter.add_scalar(f"test_{key}", value, round)
                    self.logger.info(f"round = {round}, test_rouge = {results}, total_simulated_time = {total_simulated_time}, eval_time = {eval_stop_time - eval_start_time}")
                    return {"test_rouge": results}
            else:
                
                if self.args.eval_multi_gpu:
                    batch_number = math.ceil(self.test_sample_number / self.args.eval_batch_size)
                    chunk_size = math.ceil(batch_number / len(self.args.eval_gpu_list))
                    process_args = []
                    for idx, gpu_id in enumerate(self.args.eval_gpu_list):
                        start_index = idx * chunk_size
                        end_index = start_index + chunk_size if idx != len(self.args.eval_gpu_list) - 1 else batch_number
                    
                        process_args.append((
                            gpu_id, model, self.tokenizer,
                            self.test_dataloader, start_index, end_index, self.num_labels,
                            self.logger, self.output_dict, self.args
                        ))
                    eval_pool = mp.Pool(processes=len(self.args.eval_gpu_list))
                    eval_pool.map(test_single_process_wrapper, process_args)
                    
                    used_sample_number = sum([self.output_dict[gpu_id]["test_total"] for gpu_id in self.args.eval_gpu_list])
                    test_acc = sum([self.output_dict[gpu_id]["test_correct"] for gpu_id in self.args.eval_gpu_list]) / used_sample_number
                    test_loss = sum([self.output_dict[gpu_id]["test_loss"] for gpu_id in self.args.eval_gpu_list]) / used_sample_number
                    
                    self.logger.debug(f"eval result: {self.output_dict}, total sample number: {used_sample_number}\{self.test_sample_number}")
                else:
                    test_acc, test_loss = self.test_handler(model, eval_device)
                self.writter.add_scalar("test_acc", test_acc, round)
                self.writter.add_scalar("test_loss", test_loss, round)
                self.writter.add_scalar("time_to_test_acc", test_acc, total_simulated_time)
                self.writter.add_scalar("time_to_test_loss", test_loss, total_simulated_time)
                self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}, test_acc = {test_acc}, test_loss = {test_loss}, total_simulated_time = {total_simulated_time}")
                return {"test_acc": test_acc}
        else:
            self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss} total_simulated_time={total_simulated_time}")
            return None

    def test_handler(self, model, eval_device):
        model.to(eval_device)
        model.eval()

        metrics = {
            'test_correct': 0,
            'test_loss': 0,
            'test_total': 0
        }

        loss_fct = CrossEntropyLoss()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_dataloader):
                x = batch[1].to(eval_device)
                labels = batch[4].to(eval_device)
                output = model(x)
                logits = output[0] 
                
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

                _, predicted = torch.max(logits, -1)
                correct = predicted.eq(labels).sum()

                metrics['test_correct'] += correct.item()
                metrics['test_loss'] += loss.item() * labels.size(0)
                metrics['test_total'] += labels.size(0)
        return metrics['test_correct'] / metrics['test_total'], metrics['test_loss'] / metrics['test_total']

    def read_gpu_memory_usage(self, gpu_id):
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
            meminfo = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return meminfo.free, meminfo.used, meminfo.total
        except:
            meminfo = psutil.virtual_memory()
            return meminfo.free, meminfo.free, meminfo.total
    
    def save_lora_checkpoint(self, round, model, tag):
        if type(model) is PeftModel:
            data = {}
            log_root_path = self.writter.get_logdir()
            for name, params in model.named_parameters():
                if "lora" in name:
                    data[name] = params
            log_path = os.path.join(log_root_path, f"lora_checkpoint_{tag}_{self.args.dataset}_{os.path.split(self.args.model_name)[1]}_{round}.pt")
            torch.save(data, log_path)
