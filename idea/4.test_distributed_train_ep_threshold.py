import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError("EELORA_HOME环境变量未设置。")
sys.path.append(EELORA_HOME)
print(sys.path)
import torch
import argparse
import random
import re
import concurrent.futures
import multiprocessing as mp
import threading

from copy import deepcopy
from time import time, sleep
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts, LambdaLR
from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter

from experiments.distributed.transformer_exps.initializer import add_federated_args, set_seed, check_args
from base import Watcher, Annimator, DepthAdapter
from base import time_evaluate
from base_client import ClientBase, lora_train_client
from base_server import ServerBase
from Fed import FedABOptim, FedAvg, FedSVD

class Client(ClientBase):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)

    def fft_train(self, model):
        model = model.to(self.device)

        model.train()
        optimizer = self.get_optimizer(model)
        self.load_optimizer_state_dict(optimizer)
        loss_function = self.get_loss_function()

        metrics = {
            'train_correct': 0,
            'train_loss': 0,
            'train_total': 0
        }
        for epoch in range(self.args.epochs):
            for batch_index, batch in enumerate(self.train_dataloader):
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

        return model, metrics

def train_client_process(args):
    clients, rank, rank_index, args, model, gpu_id, logger, writter, train_output_dict, gpu_locks,    clients_train_dataloader_start_index, selected_modules, client_params_save_device = args
    
    gpu_locks[gpu_id].acquire()
    print(f"rank {rank} rank_index {rank_index} {gpu_id}")
    
    if rank not in clients.keys():
        clients[rank] = Client(args, rank, logger, writter)
    if rank not in clients_train_dataloader_start_index.keys():
        clients_train_dataloader_start_index[rank] = 0
    client = clients[rank]
    client.train_dataloader_start_index = clients_train_dataloader_start_index[rank]

    local_model = model

    client, (local_model, metrics) = lora_train_client(client, local_model, gpu_id)
    if local_model is None:
        print(f"rank {rank} rank_index {rank_index} {gpu_id} failed")
        print(f"[{rank}] train metrics:{metrics}")
        local_lora = None
    else:
        local_lora = client.get_lora_parameters(local_model, selected_modules, client_params_save_device)
        del local_model
    
    clients_train_dataloader_start_index[rank] = client.train_dataloader_start_index
    
    print(f"rank {rank} rank_index {rank_index} {gpu_id} over")
    with torch.cuda.device(gpu_id):
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        gpu_locks[gpu_id].release()

    train_output_dict[rank_index] = {
        "rank": rank,
        "rank_index": rank_index,
        "local_lora": local_lora,
        "metrics": metrics
    }

def lr_lambda(epoch):
    if epoch < 10:
        return 0.002  
    else:
        return 0.01  

class Server(ServerBase):
    def __init__(self, args, logger, writter):
        super().__init__(args, logger, writter)
        self.client_list = []
        self.init_clients()
        if self.args.dataset == "squad2.0" and self.args.eval_multi_gpu:
            self.manager = mp.Manager()
            self.clients = self.manager.dict()
            self.clients_train_dataloader_start_index = self.manager.dict()
            self.train_output_dict = self.manager.dict()
            self.gpu_locks = self.manager.dict()
            for i in range(torch.cuda.device_count()):
                self.gpu_locks[i] = self.manager.Lock()
        
        self.init_dataset(is_server=True)
        self.test_thread = None

    def fft_run(self):
        model = self.model
        model = model.to(self.device)
        for name in self.model.state_dict():
            self.logger.info(f"{name}")

        target_modules = fr".*\.attention\.self\.(query|value)\.weight"
        for name, param in model.named_parameters():
            
            if re.match(target_modules, name):
                param.requires_grad = True
            else:
                param.requires_grad = False

        for name, param in model.named_parameters():
            self.logger.info(f"{name} {param.requires_grad}")

        watcher = Watcher(model, self.logger, self.writter, self.args)

        for round in range(self.args.comm_round):
            global_model_sd = dict()
            total_sample_num = 0
            train_metrics = {
                'train_correct': 0,
                'train_loss': 0,
                'train_total': 0
            }

            sampled_client_rank = random.sample(
                list(range(1, self.client_number+1)), 
                self.args.client_num_per_round
            )
            self.logger.info(f"[{round}] client:{sampled_client_rank}")

            for rank_index, rank in enumerate(sampled_client_rank):

                if rank not in self.clients.keys():
                    self.clients[rank] = Client(self.args, rank, self.logger, self.writter)
                client = self.clients[rank]
            
                local_model, metrics = client.fft_train(deepcopy(model))

                global_model_sd = self.aggregate(global_model_sd, local_model.state_dict(), client.sample_num)
                total_sample_num += client.sample_num
                train_metrics['train_correct'] += metrics['train_correct']
                train_metrics['train_loss'] += metrics['train_loss']
                train_metrics['train_total'] += metrics['train_total']

                if len(self.clients.keys()) > self.args.client_pool_cache_size:
                    removed_key = random.choice(list(self.clients.keys()))
                    del self.clients[removed_key]
                    self.logger.info(f"remove Client {removed_key} from clients")

                self.logger.info(f"[{round}] {rank_index+1} / {self.args.client_num_per_round}, {len(self.clients)} / {self.args.client_pool_cache_size}")

            for name in global_model_sd.keys():
                if name.endswith("weight") or name.endswith("bias"):
                    global_model_sd[name] /= float(total_sample_num)

            train_acc, train_loss = train_metrics['train_correct'] / train_metrics['train_total'], train_metrics['train_loss'] / train_metrics['train_total']
            self.writter.add_scalar("train_acc", train_acc, round)
            self.writter.add_scalar("train_loss", train_loss, round)

            if self.args.watch_param:
                ret = watcher.watch(deepcopy(model), round)
                
                self.logger.info(f"effective perturbation for each transformer in {round} {ret}")

            if round % self.args.test_interval == 0:
                test_acc, test_loss = self.test(model)
                self.writter.add_scalar("test_acc", test_acc, round)
                self.writter.add_scalar("test_loss", test_loss, round)
                self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}, test_acc = {test_acc}, test_loss = {test_loss}")
            else:
                self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}")

    def lora_run(self):
        assert self.args.use_lora == True

        self.hyper_parameter_updater()

        if self.args.model_type == "bert":
            layer_number = len(self.model.bert.encoder.layer)
        elif self.args.model_type == "roberta":
            layer_number = len(self.model.roberta.encoder.layer)
        elif self.args.model_type == "distilbert":
            layer_number = len(self.model.distilbert.transformer.layer)
        elif self.args.model_type == "llama3.2":
            layer_number = len(self.model.model.layers)
            
        selected_layer_indices = list(range(layer_number))
        target_modules = [
            f"{layer_index}.{lora_ft_part}"
            for layer_index in selected_layer_indices
            for lora_ft_part in self.args.lora_ft_parts
        ]
        self.init_lora_model(target_modules)
        model = self.model
        self.lora_ft_selected_layers(selected_layer_indices, model)
        self.logger.info("init model")
        self.print_trainable_model_parts(model)
        trainable_params, all_params = self.get_trainable_parameters_number(model)
        self.logger.info(f"trainable params: {trainable_params}/{all_params}={trainable_params/all_params*100}%")
        
        selected_modules = {}
        
        for layer_index in selected_layer_indices:
            layer_modules = []
            for lora_ft_part in self.args.lora_ft_parts:
                layer_modules.append(lora_ft_part)
            selected_modules[layer_index] = layer_modules

        best_train_acc = 0
        total_simulated_time = 0
        if self.args.watch_param:
            watcher = Watcher(model, self.logger, self.writter, self.args)
            adapter = DepthAdapter(logger, args, layer_number)

        optimizer = torch.optim.SGD(model.parameters(), lr=self.args.lr)
        lr_scheduler = CosineAnnealingLR(
            optimizer=optimizer,

            T_max=self.args.comm_round,
            eta_min=self.args.min_lr
        )

        ep_ret = None
        if torch.cuda.is_available() and self.args.save_gpu_id != -1:
            client_params_save_device = torch.device(f"cuda:{self.args.save_gpu_id}")
        else:
            client_params_save_device = torch.device("cpu")

        gpu_list = list(range(torch.cuda.device_count()))

        for round in range(self.args.comm_round):            
            
            self.logger.info(f"selected modules:{selected_modules}")
            self.logger.info(f"{self.args.eval_gpu_list}")

            train_metrics = {
                'train_correct': 0,
                'train_loss': 0,
                'train_total': 0
            }
            train_res_list = []
            client_round_time = 0

            sampled_client_rank = random.sample(
                list(range(1, self.client_number+1)), 
                self.args.client_num_per_round
            )
            self.logger.info(f"[{round}] client:{sampled_client_rank}")

            model.cpu()
            model.train()

            for rank_index, rank in enumerate(sampled_client_rank):
                if rank not in self.clients.keys():
                    self.clients[rank] = Client(self.args, rank, self.logger, None)
            if self.args.computation_time_evaluate:
                start_time = time()

            for rank_index, rank in enumerate(sampled_client_rank):
                free, used, total = self.read_gpu_memory_usage(self.args.gpu_id)
                free, used, total = free / pow(1024, 3), used / pow(1024, 3), total / pow(1024, 3)
                self.logger.info(f"gpu memory usage: free {free} GB, used {used} GB, total {total} GB")
                
                if rank not in self.clients.keys():
                    self.clients[rank] = Client(self.args, rank, self.logger, self.writter)
                if rank not in self.clients_train_dataloader_start_index.keys():
                    self.clients_train_dataloader_start_index[rank] = 0
                client = self.clients[rank]
                client.train_dataloader_start_index = self.clients_train_dataloader_start_index[rank]

                ft_gpu_id = self.args.gpu_id

                if self.args.computation_time_evaluate:
                    local_model = model
                else:
                    local_model = deepcopy(model)
                torch.cuda.empty_cache()
                
                free, used_1, total = self.read_gpu_memory_usage(self.args.gpu_id)
                free, used_1, total = free / pow(1024, 3), used_1 / pow(1024, 3), total / pow(1024, 3)
                self.logger.info(f"[{rank_index+1}] gpu memory usage: free {free} GB, used {used_1} GB, total {total} GB")
                
                client, (local_model, metrics) = lora_train_client(client, local_model, ft_gpu_id)
                
                free, used_2, total = self.read_gpu_memory_usage(self.args.gpu_id)
                free, used_2, total = free / pow(1024, 3), used_2 / pow(1024, 3), total / pow(1024, 3)
                self.logger.info(f"[{rank_index+1}] gpu memory usage: free {free} GB, used {used_2} GB, total {total} GB")
                self.logger.info(f"[{rank_index+1}] used in training: {used_2 - used_1} GB")
                
                client_rank = client.rank
                self.clients_train_dataloader_start_index[rank] = client.train_dataloader_start_index
                
                if local_model is None:
                    self.logger.info(f"[{round}] {rank_index+1} failed")
                    torch.cuda.empty_cache()
                    continue
                self.logger.info(f"[{client_rank}] train metrics:{metrics}")

                local_lora = self.get_lora_parameters(local_model, selected_modules, client_params_save_device)
                train_metrics['train_correct'] += metrics['train_correct']
                train_metrics['train_loss'] += metrics['train_loss']
                train_metrics['train_total'] += metrics['train_total']
                del local_model
                torch.cuda.empty_cache()

                train_res_list.append(
                    {
                        "lora": local_lora,
                        "train_acc": metrics['train_correct']*1.0/metrics['train_total'],
                        "train_loss": metrics['train_loss']*1.0/metrics['train_total']
                    }
                )

                communication_time, computation_time = time_evaluate(args, rank, model)
                client_round_time = max(client_round_time, communication_time + computation_time)

                if len(self.clients.keys()) > self.args.client_pool_cache_size:
                    removed_key = random.choice(list(self.clients.keys()))
                    del self.clients[removed_key]
                    self.logger.info(f"remove Client {removed_key} from clients")

                self.logger.info(f"[{round}] {rank_index+1}, {len(train_res_list)} / {self.args.client_num_per_round}, {len(self.clients)} / {self.args.client_pool_cache_size}")

            lr_scheduler.step()
            self.writter.add_scalar("lr", self.args.lr, round)
            self.args.lr = lr_scheduler.get_lr()[0]

            if self.args.computation_time_evaluate:
                end_time = time()

                print(
                    end_time-start_time,
                    (end_time-start_time) / self.args.client_num_per_round / self.get_trainable_parameters_number()[0] * 1024 * 1000)
                exit(0)

            round_time = client_round_time
            total_simulated_time += round_time
            self.writter.add_scalar("round_time", round_time, round)

            if train_metrics['train_total'] != 0:
                train_acc, train_loss = train_metrics['train_correct'] / train_metrics['train_total'], train_metrics['train_loss'] / train_metrics['train_total']
                if best_train_acc < train_acc:
                    best_train_acc = train_acc
                self.writter.add_scalar("train_acc", train_acc, round)
                self.writter.add_scalar("train_loss", train_loss, round)
                self.writter.add_scalar("time_to_train_acc", train_acc, total_simulated_time)
                self.writter.add_scalar("time_to_train_loss", train_loss, total_simulated_time)

            train_res_list = self.aggregation_filter(train_res_list, best_train_acc)
            local_lora_list = [train_res['lora'] for train_res in train_res_list]

            self.hyper_parameter_updater(round+1)

            if len(local_lora_list) != 0:
                global_lora, layer_lora_ft_part_r_list, layer_lora_ft_part_w_list = self.federated_reduce(local_lora_list, round)
                
                self.put_lora_parameters(global_lora, model, selected_modules)
            else:
                self.logger.info("No qualified update. Only log train acc.")

            if self.args.watch_param:
                
                ep_ret = watcher.watch(global_lora=global_lora, layer_lora_ft_part_w_list=None, selected_modules=selected_modules)
                self.logger.info(f"effective perturbation for each transformer in {round} {ep_ret}")
                
                watcher.tensorboard_logger(self.writter, round, train_acc, ep_ret)
                selected_modules = adapter.forward(ep_ret)
                self.lora_ft_selected_matrices(selected_modules, model)

            if round % self.args.test_interval == 0:
                model.cpu()
                eval_model = deepcopy(model)
                eval_gpu_id = self.args.eval_gpu_id
                eval_device = torch.device(f"cuda:{eval_gpu_id}")
                self.logger.info(f"eval_device {eval_device}")

                if self.test_thread is None:
                    eval_result = self.test(round, eval_model, eval_device, train_acc, train_loss, total_simulated_time)
                    
if __name__ == "__main__":
    mp.set_start_method('spawn')

    parser = argparse.ArgumentParser()
    parser = add_federated_args(parser)
    args = parser.parse_args()
    args.evaluate_during_training_steps = 200 
    check_args(args)

    datetime_str = utils.get_datetime_str()
    log_root_path = utils.path_join(
        args.log_root_dir,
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

    print("hello world")
