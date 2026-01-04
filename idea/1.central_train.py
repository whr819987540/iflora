import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
print(sys.path)
import torch
import argparse
import re
import multiprocessing as mp
import threading

from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter
from peft import LoraConfig, get_peft_model
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from datasets import Dataset
from copy import deepcopy

from data_manager.text_classification_data_manager import TextClassificationDataManager
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor
from experiments.distributed.transformer_exps.initializer import add_federated_args, set_seed
from idea.base import Base, Annimator, Watcher, get_preprocess_function
from idea.base_server import ServerBase

class Server(ServerBase):
    def __init__(self, args, logger, writter):
        self.args = args
        self.rank = 0
        self.logger = logger
        self.writter = writter

        self.init_dataset_attributes()
        
        self.init_device()
        
        self.init_model_args()
        self.init_model(is_server=True)
        self.init_dataset()
        self.init_mp_eval()
        self.test_thread = None
        
    def init_dataset(self):
        if self.args.dataset == "squad2.0":
            dataset_path = os.path.join(self.args.dataset_root_dir, "SQuAD2.0")
            
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, False)
            raw_path = os.path.join(dataset_path, "train_no_empty_answer.json")
            preprocessed_path = os.path.join(dataset_path, f"train_no_empty_answer_preprocessed_{self.args.model_name}_BS={self.args.train_batch_size}_central.json")
            if os.path.exists(preprocessed_path):
                self.train_dataset = Dataset.from_json(preprocessed_path)
            else:

                self.train_dataset = Dataset.from_json(raw_path)
                self.train_dataset = self.train_dataset.shuffle(seed=self.args.manual_seed)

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
            logger.info(f"len(self.train_dataloader): {len(self.train_dataloader)}")
            
            preprocess_function = get_preprocess_function(self.args.model_name, self.args.dataset, True)
            raw_path = os.path.join(dataset_path, "validation_no_empty_answer.json")
            preprocessed_path = os.path.join(dataset_path, f"validation_no_empty_answer_preprocessed_{self.args.model_name}_central.json")
            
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

            res = dm.load_federated_data(process_id=self.rank, test_only=False)
            self.train_dataloader = res[1]
            self.test_dataloader = res[2]

    def init_lora_model(self):
        self.logger.info(f"FFT model: {self.model}")

        save_range = list(range(self.args.ft_start_index, self.args.ft_stop_index))
        self.logger.info(f"save_range: {save_range}")
        target_modules = []
        for layer_index in save_range:
            for lora_module in self.args.lora_ft_parts:
                target_modules.append(f"{layer_index}.{lora_module}")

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

    def run(self):
        if self.args.use_lora:
            self.init_lora_model()
            model = self.model.to(self.device)
        else:
            model = self.model.to(self.device)
            for name, param in model.named_parameters():
                self.logger.info(f"{name}, {param.requires_grad}")
            
            target_modules = fr".*\.attention\.(self\.(query|value)|output\.dense)"

            for name, param in model.named_parameters():
                
                if re.match(target_modules, name):
                    param.requires_grad = True
                else:
                    param.requires_grad = False

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.logger.info(f"{name} {param.requires_grad}")

        trainable_params, all_params = self.get_trainable_parameters_number(model)
        self.logger.info(f"trainable params: {trainable_params}/{all_params}={trainable_params/all_params*100}%")

        loss_function = self.get_loss_function()
        optimizer = self.get_optimizer(model)

        lr_scheduler = CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.args.T_max,

            eta_min=self.args.min_lr
        )

        if self.args.watch_param:
            watcher = Watcher(model, self.logger, self.writter, self.args)
            annimator = Annimator(['train_acc'] + [f"{i}" for i in range(len(model.bert.encoder.layer))])
        
        self.logger.info(f"model on device: {next(iter(model.parameters())).device}")
        self.logger.info(f"train dataset batches :{len(self.train_dataloader)}")

        train_acc = 0
        for round in range(self.args.comm_round):
            train_metrics = {
                'train_correct': 0,
                'train_loss': 0,
                'train_total': 0
            }
            ep_list = None
            steps = 0
            
            for batch_index, batch in enumerate(self.train_dataloader):
                model.train()
                torch.cuda.empty_cache()
                iteration = round * len(self.train_dataloader) + batch_index
                samples = iteration * self.args.train_batch_size
                if self.args.model_type in ["llama3.2", "gemma2"]:

                    try:
                        input_ids_list = batch["input_ids"].to(self.device)
                        attention_mask_list = batch["attention_mask"].to(self.device)
                        labels_list = batch["labels"].to(self.device)
                        
                        outputs = model(input_ids=input_ids_list, attention_mask=attention_mask_list, labels=labels_list)
                        loss = outputs.loss / self.args.accumulate_steps
                        loss.backward()
                        steps += 1
                        if steps % self.args.accumulate_steps == 0:
                            steps = 0
                            optimizer.step()
                            optimizer.zero_grad()
                        del outputs
                    except torch.OutOfMemoryError:
                        self.logger.info("out of memory")
                        with torch.cuda.device(f'cuda:{self.args.gpu_id}'):
                            torch.cuda.empty_cache()
                            torch.cuda.ipc_collect()
                        continue

                    train_metrics['train_loss'] += loss.item() * self.args.accumulate_steps * input_ids_list.shape[0]
                    train_metrics['train_total'] += input_ids_list.shape[0]
                else:
                    x = batch[1].to(self.device)
                    labels = batch[4].to(self.device)
                    output = model(x)
                    logits = output[0] 
                    
                    loss = loss_function(logits.view(-1, self.num_labels), labels.view(-1))
                    loss.backward()
                    optimizer.step()

                    _, predicted = torch.max(logits, -1)
                    correct = predicted.eq(labels).sum()

                    train_metrics['train_correct'] += correct.item()
                    train_metrics['train_loss'] += loss.item() * labels.size(0)
                    train_metrics['train_total'] += labels.size(0)

                if self.args.watch_param:

                    ret = watcher.watch(model, round)
                    if ep_list is None:
                        ep_list = ret
                    else:
                        for key, value in ret.items():
                            ep_list[key] += value
                    print(ret)

                    if batch_index % 10 == 0:
                        train_acc, train_loss = train_metrics['train_correct'] / train_metrics['train_total'], train_metrics['train_loss'] / train_metrics['train_total']

                        data = {"train_acc" : train_acc}
                        for i in range(len(ret)):
                            if self.args.use_lora:
                                data[f"{i}_query"] = ret[i][0]
                                data[f"{i}_value"] = ret[i][1]
                            else:
                                data[f"{i}_query"] = ret[i][0]
                                data[f"{i}_key"] = ret[i][1]
                                data[f"{i}_value"] = ret[i][2]
                        self.writter.add_scalars(
                            "ep", data,
                            round * len(self.train_dataloader) + batch_index
                        )
                        
                        data = {"train_acc" : train_acc}
                        for i in range(len(ret)):
                            data[f"{i}"] = sum(ret[i]) / len(ret[i])
                        self.writter.add_scalars(
                            "ep_avg", data,
                            round * len(self.train_dataloader) + batch_index
                        )

                        self.logger.info(f"ret in [{round} {batch_index}]: {ret}")
                
                if iteration % 100 == 0:
                    self.logger.info(f"iteration {iteration}")
                if iteration % 4000 == 0:

                    self.save_lora_checkpoint(iteration, model, "central")

                if iteration % 4000 == 0:
                    train_loss = train_metrics['train_loss'] / train_metrics['train_total']
                    train_metrics = {
                        'train_correct': 0,
                        'train_loss': 0,
                        'train_total': 0
                    }
                    self.logger.info(f"[{batch_index}] train_loss: {train_loss}")
                    
                    model.cpu()
                    eval_model = deepcopy(model)
                    eval_gpu_id = self.args.eval_gpu_id
                    eval_device = torch.device(f"cuda:{eval_gpu_id}")
                    if self.test_thread is not None:
                        self.test_thread.join()
                    self.test_thread = threading.Thread(target=ServerBase.test, args=(self, iteration, eval_model, eval_device, 0, 0, 0))
                    self.test_thread.start()
                    model.to(self.device)

    def test(self, model):
        model.eval()

        metrics = {
            'test_correct': 0,
            'test_loss': 0,
            'test_total': 0
        }

        loss_function = self.get_loss_function()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_dataloader):
                x = batch[1].to(self.device)
                labels = batch[4].to(self.device)
                output = model(x)
                logits = output[0] 

                loss = loss_function(logits.view(-1, self.num_labels), labels.view(-1))

                _, predicted = torch.max(logits, -1)
                correct = predicted.eq(labels).sum()

                metrics['test_correct'] += correct.item()
                metrics['test_loss'] += loss.item() * labels.size(0)
                metrics['test_total'] += labels.size(0)

        return metrics['test_correct'] / metrics['test_total'], metrics['test_loss'] / metrics['test_total']

if __name__ == "__main__":
    mp.set_start_method('spawn')
    
    parser = argparse.ArgumentParser()
    parser = add_federated_args(parser)
    args = parser.parse_args()
    args.evaluate_during_training_steps = 200 

    datetime_str = utils.get_datetime_str()
    log_root_path = utils.path_join(
        os.path.dirname(utils.get_abs_path(__file__)), 
        "logs", 
        datetime_str
    )
    os.makedirs(log_root_path, exist_ok=True)
    logger = get_logger(
        args.log_level, 
        args.lora_reduce_method, 
        utils.path_join(log_root_path, "log.log"),
    )
    logger.info(args)
    logger.info(log_root_path)

    writter = get_SummaryWriter(
        log_root_path
    )

    set_seed(args.manual_seed)

    server = Server(args, logger, writter)
    server.run()
