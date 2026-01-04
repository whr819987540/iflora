import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError("EELORA_HOME环境变量未设置。")
sys.path.append(EELORA_HOME)
print(sys.path)
import torch
import argparse
import logging
import random
import h5py

from copy import deepcopy
from torch.nn import CrossEntropyLoss
from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter

from data_manager.text_classification_data_manager import TextClassificationDataManager
from data_preprocessing.text_classification_preprocessor import TLMPreprocessor
from experiments.distributed.transformer_exps.initializer import add_federated_args, set_seed, check_args
from base import Base

class Client(Base):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)
        self.init_dataset()
        self.sample_number = 0

    def init_dataset(self):
        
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
        print(res[4].keys())
        self.train_dataloader = res[4][self.rank-1]

    def train(self, global_model):
        model = deepcopy(global_model)
        model = model.to(self.device)
        model.train()
        loss_fct = CrossEntropyLoss()
        optim = torch.optim.Adam(model.parameters(), lr=self.args.lr)

        metrics = {
            'train_correct': 0,
            'train_loss': 0,
            'train_total': 0
        }
        for epoch in range(self.args.epochs):
            for batch_index, batch in enumerate(self.train_dataloader):
                optim.zero_grad()
                x = batch[1].to(self.device)
                labels = batch[4].to(self.device)
                output = model(x)
                logits = output[0] 
                
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
                loss.backward()
                optim.step()

                _, predicted = torch.max(logits, -1)
                correct = predicted.eq(labels).sum()

                metrics['train_correct'] += correct.item()
                metrics['train_loss'] += loss.item() * labels.size(0)
                metrics['train_total'] += labels.size(0)

        return model, metrics

class Server(Base):
    def __init__(self, args, logger, writter):
        super().__init__(args, 0, logger, writter)
        self.client_list = []
        self.args = args
        self.init_clients()
        self.init_dataset()
        
        self.lora_rank = 8
        self.lora_alpha = 16        

    def init_dataset(self):
        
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
        self.test_dataloader = res[2]

    def init_clients(self):
        if self.args.client_num == 0:
            with h5py.File(self.args.partition_file_path, "r", swmr=True) as partition_file:
                self.client_number = partition_file[self.args.partition_method]["n_clients"][()]
        else:
            self.client_number = self.args.client_num

        self.client_list = []
        
        for rank in range(1, self.client_number+1):
            self.client_list.append(Client(self.args, rank, self.logger, self.writter))

    def run(self):
        self.model = self.model.to(self.device)
        global_model = self.model
        for name in self.model.state_dict():
            print(name)
        for round in range(self.args.comm_round):
            global_model_sd = dict()
            total_sample_num = 0
            train_metrics = {
                'train_correct': 0,
                'train_loss': 0,
                'train_total': 0
            }
            for client in random.sample(self.client_list, self.args.client_num_per_round):
                local_model, metrics = client.train(global_model)
                
                global_model_sd = self.aggregate(global_model_sd, local_model.state_dict(), client.sample_num)
                total_sample_num += client.sample_num
                train_metrics['train_correct'] += metrics['train_correct']
                train_metrics['train_loss'] += metrics['train_loss']
                train_metrics['train_total'] += metrics['train_total']

            for name in global_model_sd.keys():
                if name.endswith("weight") or name.endswith("bias"):
                    global_model_sd[name] /= float(total_sample_num)

            train_acc, train_loss = train_metrics['train_correct'] / train_metrics['train_total'], train_metrics['train_loss'] / train_metrics['train_total']

            if round % 10 == 0:
                global_model.load_state_dict(global_model_sd)
                test_acc, test_loss = self.test()
                logging.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}, test_acc = {test_acc}, test_loss = {test_loss}")
            else:
                logging.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}")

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

    def test(self):
        model = self.model
        model.eval()

        metrics = {
            'test_correct': 0,
            'test_loss': 0,
            'test_total': 0
        }

        loss_fct = CrossEntropyLoss()

        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_dataloader):
                x = batch[1].to(self.device)
                labels = batch[4].to(self.device)
                output = model(x)
                logits = output[0] 
                
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

                _, predicted = torch.max(logits, -1)
                correct = predicted.eq(labels).sum()

                metrics['test_correct'] += correct.item()
                metrics['test_loss'] += loss.item() * labels.size(0)
                metrics['test_total'] += labels.size(0)
        return metrics['test_correct'] / metrics['test_total'], metrics['test_loss'] / metrics['test_total']

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser = add_federated_args(parser)
    args = parser.parse_args()
    args.evaluate_during_training_steps = 200 
    check_args(args)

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
