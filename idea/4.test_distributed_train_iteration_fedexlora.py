import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
print(sys.path)
import torch
import argparse
import random
import re
import multiprocessing as mp
import threading
import queue
import inspect

from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter
from copy import deepcopy
from time import time
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from pympler import asizeof
from types import SimpleNamespace

from experiments.distributed.transformer_exps.initializer import add_federated_args, check_args, set_seed
from idea.base import Watcher, Annimator
from idea.base import time_evaluate
from idea.base_client import ClientBase, lora_train_client
from idea.base_server import ServerBase
from idea.base import set_object_attr, get_object_attr

def create_client(args, rank, logger, writter):
    Client(args, rank, logger, writter)

class Client(ClientBase):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)

class Server(ServerBase):
    def __init__(self, args, logger, writter):
        super().__init__(args, logger, writter)

    def fft_run(self):
        global_model = self.model
        global_model = global_model.to(self.device)
        for name in self.model.state_dict():
            self.logger.info(f"{name}")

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
                if rank not in self.clients_train_dataloader_start_index.keys():
                    self.clients_train_dataloader_start_index[rank] = 0
                client = self.clients[rank]
                client.train_dataloader_start_index = self.clients_train_dataloader_start_index[rank]

                local_model = deepcopy(global_model)
                
                local_model, metrics = client.fft_train(model = global_model)
                self.clients_train_dataloader_start_index[rank] = client.train_dataloader_start_index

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

            if round % self.args.test_interval == 0:
                test_acc, test_loss = self.test(global_model)
                self.writter.add_scalar("test_acc", test_acc, round)
                self.writter.add_scalar("test_loss", test_loss, round)
                self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}, test_acc = {test_acc}, test_loss = {test_loss}")
            else:
                self.logger.info(f"round = {round}, train_acc = {train_acc}, train_loss = {train_loss}")

    def put_lora_parameters(self, lora_parameters, delta_w_res_u_v_list, model, selected_modules):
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
                U, V = delta_w_res_u_v_list[layer_index][module]
                delta_w_res = U @ V
                if self.args.model_type in ['bert', 'roberta']:
                    frozen_w = get_object_attr(layer, f"{module}.base_layer.weight").clone().detach().to(delta_w_res.device)
                elif self.args.model_type in ["llama3.2", "gemma2"]:
                    frozen_w = get_object_attr(layer, f"{module}.weight").clone().detach().to(delta_w_res.device)
                scaling = self.args.lora_alpha / self.args.lora_rank
                global_w = torch.nn.Parameter((frozen_w + delta_w_res)*scaling, requires_grad=False)
                lora_A_weight = torch.nn.Parameter(lora_param[0].clone().detach())
                lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                
                set_object_attr(layer, f"{module}.base_layer.weight", global_w)
                set_object_attr(layer, f"{module}.lora_A.default.weight", lora_A_weight)
                set_object_attr(layer, f"{module}.lora_B.default.weight", lora_B_weight)

    def lora_run(self):
        assert self.args.use_lora == True            

        self.hyper_parameter_updater()

        ft_start_index = self.args.ft_start_index
        self.args.ft_start_index = 0
        ft_stop_index = self.args.ft_stop_index
        if self.args.model_type == "bert":
            self.args.ft_stop_index = len(self.model.bert.encoder.layer)
        elif self.args.model_type == "roberta":
            self.args.ft_stop_index = len(self.model.roberta.encoder.layer)
        elif self.args.model_type == "llama3.2":
            self.args.ft_stop_index = len(self.model.model.layers)
        selected_layer_indices = list(range(ft_start_index, ft_stop_index))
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

        optimizer = self.get_optimizer(model)
        lr_scheduler = CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.args.T_max,
            eta_min=self.args.min_lr
        )

        local_lora_list = None
        client_params_save_device = torch.device(f"cuda:{self.args.save_gpu_id}")
        eval_result_queue = queue.Queue()
        eval_result = None

        for round in range(self.args.comm_round):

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

            if self.args.computation_time_evaluate:
                for rank_index, rank in enumerate(sampled_client_rank):
                    if rank not in self.clients.keys():
                        self.clients[rank] = Client(self.args, rank, self.logger, self.writter)
                    if rank not in self.clients_train_dataloader_start_index.keys():
                        self.clients_train_dataloader_start_index[rank] = 0
                start_time = time()
                round_time_list = []

            for rank_index, rank in enumerate(sampled_client_rank):
                free, used, total = self.read_gpu_memory_usage(self.args.gpu_id)
                free, used, total = free / pow(1024, 3), used / pow(1024, 3), total / pow(1024, 3)
                self.logger.info(f"[{rank_index+1}] before training, gpu memory usage: free {free} GB, used {used} GB, total {total} GB")
                
                if rank not in self.clients.keys():
                    self.clients[rank] = Client(self.args, rank, self.logger, self.writter)
                if rank not in self.clients_train_dataloader_start_index.keys():
                    self.clients_train_dataloader_start_index[rank] = 0

                client = self.clients[rank]
                client.train_dataloader_start_index = self.clients_train_dataloader_start_index[rank]

                ft_gpu_id = self.args.gpu_id

                if self.args.computation_time_evaluate:
                    local_model = model
                    round_start_time = time()
                else:
                    local_model = deepcopy(model)
                torch.cuda.empty_cache()

                client, (local_model, metrics) = lora_train_client(client, local_model, ft_gpu_id)

                if self.args.computation_time_evaluate:
                    round_end_time = time()
                    round_time = round_end_time - round_start_time
                    round_time_list.append(round_time)
                    self.logger.info(f"[{round}] {rank_index+1} / {self.args.client_num_per_round}, {len(self.clients)}, time: {round_time} s")
                    continue
                
                client_rank = client.rank
                self.clients_train_dataloader_start_index[rank] = client.train_dataloader_start_index
                
                if local_model is None:
                    free, used, total = self.read_gpu_memory_usage(self.args.gpu_id)
                    free, used, total = free / pow(1024, 3), used / pow(1024, 3), total / pow(1024, 3)
                    self.logger.info(f"[{rank_index+1}] after training, gpu memory usage: free {free} GB, used {used} GB, total {total} GB")
                    self.logger.info(f"[{round}] {rank_index+1} failed")
                    continue
                
                self.logger.info(f"[{client_rank}] train metrics:{metrics}")

                local_lora = self.get_lora_parameters(local_model, selected_modules, client_params_save_device)
                train_metrics['train_correct'] += metrics['train_correct']
                train_metrics['train_loss'] += metrics['train_loss']
                train_metrics['train_total'] += metrics['train_total']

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

                del local_model
                torch.cuda.empty_cache()
                self.logger.info(f"[{round}] {rank_index+1} / {self.args.client_num_per_round}, {len(self.clients)} / {self.args.client_pool_cache_size} {asizeof.asizeof(client)/1024/1024}")

            if self.args.computation_time_evaluate:
                end_time = time()

                print(
                    "total_time", end_time-start_time,
                    "client_number", self.args.client_num_per_round,
                    "local step", self.args.local_steps,
                    "step time", (end_time-start_time) / (self.args.client_num_per_round * self.args.local_steps)
                )
                self.logger.info(f"round time list: {round_time_list}, avg: {(sum(round_time_list)-max(round_time_list)-min(round_time_list))/(len(round_time_list)-2)}, {sum(round_time_list)/len(round_time_list)}")
                if round == 5:
                    exit(0)
                else:
                    continue

            lr_scheduler.step()
            self.writter.add_scalar("lr", self.args.lr, round)
            self.args.lr = lr_scheduler.get_lr()[0]

            if len(train_res_list) == 0:
                continue
            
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
                (global_lora, delta_w_res_u_v_list), layer_lora_ft_part_r_list, layer_lora_ft_part_w_list = self.federated_reduce(local_lora_list, round)
                for layer_index in delta_w_res_u_v_list:
                    for lora_ft_part in delta_w_res_u_v_list[layer_index]:
                        U, V = delta_w_res_u_v_list[layer_index][lora_ft_part]
                        self.logger.debug(f"layer {layer_index} part {lora_ft_part} delta_w_res U shape {U.shape}, V shape {V.shape}")
                
                self.put_lora_parameters(global_lora, delta_w_res_u_v_list, model, selected_modules)
                if self.args.model_type == ["bert", "roberta"]:
                    self.logger.info(f"weight {model.base_model.model.bert.encoder.layer[0].attention.self.query.base_layer.weight.sum()}")
                elif self.args.model_type == ["llama3.2"]:
                    self.logger.info(f"weight {model.base_model.model.model.layers[0].self_attn.q_proj.base_layer.weight.sum()}")

            else:
                self.logger.info("No qualified update. Only log train acc.")
            
            round_time = client_round_time
            for layer_index in delta_w_res_u_v_list:
                for lora_ft_part in delta_w_res_u_v_list[layer_index]:
                    for element in delta_w_res_u_v_list[layer_index][lora_ft_part]:
                        model_bytes += element.numel() * element.element_size()
                        logger.debug(f"layer {layer_index} part {lora_ft_part} delta_w_res U/V shape {element.shape}, delta_w_res U/V size {element.numel()}")
            round_time += (model_bytes / pow(1024, 2)) / (min([self.clients[rank].profile['communication'] for rank in sampled_client_rank]) / 8 / 1024)
            total_simulated_time += round_time
            self.writter.add_scalar("round_time", round_time, round)

            if self.args.watch_param:
                ep_ret = watcher.watch(layer_lora_ft_part_w_list, selected_modules)
                self.logger.info(f"effective perturbation for each transformer in {round} {ep_ret}")
                
                watcher.tensorboard_logger(self.writter, round, train_acc, ep_ret)

            del global_lora, local_lora_list, train_res_list
            model.cpu()
            eval_model = deepcopy(model)
            eval_gpu_id = self.args.eval_gpu_id
            eval_device = torch.device(f"cuda:{eval_gpu_id}")
            self.logger.info(f"eval_device {eval_device}")

            if self.args.test_interval != 0 and round % self.args.test_interval == 0:
                if self.test_thread is not None:
                    eval_result = eval_result_queue.get()
                    self.test_thread.join()
                self.test_thread = threading.Thread(target=self.test, args=(round, eval_model, eval_device, train_acc, train_loss, total_simulated_time, eval_result_queue))
                self.test_thread.start()

    def lora_train_client_and_extract_lora(self, client, local_model, ft_gpu_id, selected_modules, client_params_save_device):
        client, local_model, metrics = lora_train_client(client, local_model, ft_gpu_id)
        local_lora = self.get_lora_parameters(local_model, selected_modules, client_params_save_device)
        torch.cuda.empty_cache()
        return client, local_lora, metrics

if __name__ == "__main__":
    mp.set_start_method('spawn')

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

    print("hello world")
