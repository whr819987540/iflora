import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
print(sys.path)
import multiprocessing as mp
import torch
import argparse
import random
import re
import concurrent.futures
import threading

from time import time
from copy import deepcopy
from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts
from whru import utils
from whru.log import get_logger
from whru.tensorboard import get_SummaryWriter

from experiments.distributed.transformer_exps.initializer import add_federated_args, check_args, set_seed
from base import Watcher, Annimator
from base import time_evaluate
from base_client import ClientBase, lora_train_client
from base_server import ServerBase

def get_object_attr(object, attr):
    for a in attr.split("."):
        object = getattr(object, a)
    return object

def set_object_attr(obj, attr, value):
    attrs = attr.split(".")
    for a in attrs[:-1]:
        obj = getattr(obj, a)
    setattr(obj, attrs[-1], value)

def FedAvg(lora_locals, logger):
    
    lora_avg = deepcopy(lora_locals[0])

    for i in range(1, len(lora_locals)):   
        for layer_index in lora_locals[i]:
            for lora_ft_part in lora_locals[i][layer_index]:
                lora_avg[layer_index][lora_ft_part][0] = torch.add(
                    lora_avg[layer_index][lora_ft_part][0], 
                    lora_locals[i][layer_index][lora_ft_part][0]
                )

    for layer_index in lora_avg:
        for lora_ft_part in lora_avg[layer_index]:
            lora_avg[layer_index][lora_ft_part][0] = torch.div(
                lora_avg[layer_index][lora_ft_part][0],
                len(lora_locals)
            )
    
    return lora_avg

class Client(ClientBase):
    def __init__(self, args, rank, logger, writter):
        super().__init__(args, rank, logger, writter)

class Server(ServerBase):
    def __init__(self, args, logger, writter):
        super().__init__(args, logger, writter)

    def get_lora_parameters(self, model, selected_modules, device):
        """
            get lora parameters from model
            
            selected_modules: dict, key is layer_index, 
            value is list of module name (e.g., attention.self.query, attention.self.key)
        Returns:
            lora_parameters (dict[dict[list[tensor]]]): # layer_index, matrix, [lora_B]
        """

        lora_parameters = {}
        for layer_index, modules in selected_modules.items():
            
            if self.args.model_type == "t5":
                
                encoder_layer = get_object_attr(model, f"encoder.block.{layer_index}")
                
                decoder_layer = get_object_attr(model, f"decoder.block.{layer_index}")
                lora_layer_parameters = {}
                for lora_ft_part in modules:
                    lora_param = [
                        get_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight").clone().detach().to(device),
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
                    
                    lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                    set_object_attr(encoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight", lora_B_weight)
                    
                    lora_B_weight = torch.nn.Parameter(lora_param[1].clone().detach())
                    set_object_attr(decoder_layer, f"layer.0.{lora_ft_part}.lora_B.default.weight", lora_B_weight)
                continue
            
            if self.args.model_type == "distilbert":
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.transformer.layer.{layer_index}")
            elif self.args.model_type in ['bert', 'roberta']:
                layer = get_object_attr(model, f"base_model.model.{self.args.model_type}.encoder.layer.{layer_index}")
            elif self.args.model_type in ["llama3.2", "gemma2"]:
                layer = get_object_attr(model, f"base_model.model.model.layers.{layer_index}")
                
            for attr in modules:
                lora_param = lora_parameters[layer_index][attr]
                lora_B_weight = torch.nn.Parameter(lora_param[0].clone().detach())
                set_object_attr(layer, f"{attr}.lora_B.default.weight", lora_B_weight)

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
        target_modules = fr".*\.({layer_indices})\.({layer_parts})\.(lora_B).*"
        self.logger.info(f"target modules: {target_modules}")

        for name, param in model.named_parameters():

            if re.match(target_modules, name):
                param.requires_grad = True
            else:
                param.requires_grad = False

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
        elif self.args.model_type == "distilbert":
            self.args.ft_stop_index = len(self.model.distilbert.transformer.layer)
        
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
            watcher = Watcher(model, self.logger, self.writter, self.args, selected_layer_indices)

        optimizer = self.get_optimizer(model)
        lr_scheduler = CosineAnnealingLR(
            optimizer=optimizer,
            T_max=self.args.T_max,
            eta_min=self.args.min_lr
        )

        local_lora_list = None
        client_params_save_device = torch.device(f"cuda:{self.args.save_gpu_id}")
        
        for round in range(self.args.comm_round):
            model.train()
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

            self.print_trainable_model_parts(model)
            trainable_params, all_params = self.get_trainable_parameters_number(model)
            self.logger.info(f"trainable params: {trainable_params}/{all_params}={trainable_params/all_params*100}%")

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
                    round_start_time = time()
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
                
                if self.args.computation_time_evaluate:
                    round_end_time = time()
                    round_time_list.append(round_end_time-round_start_time)
                    self.logger.info(f"[{round}] {rank_index+1} / {self.args.client_num_per_round}, {len(self.clients)}")
                    continue
                
                client_rank = client.rank
                self.clients_train_dataloader_start_index[rank] = client.train_dataloader_start_index
                
                if local_model is None:
                    self.logger.info(f"[{round}] {rank_index+1} failed")
                    continue
                self.logger.info(f"[{client_rank}] train metrics:{metrics}")

                local_lora = self.get_lora_parameters(local_model, selected_modules, client_params_save_device)
                train_metrics['train_correct'] += metrics['train_correct']
                train_metrics['train_loss'] += metrics['train_loss']
                train_metrics['train_total'] += metrics['train_total']

                train_res_list.append({
                    "lora": local_lora,
                    "train_acc": metrics['train_correct']*1.0/metrics['train_total'],
                    "train_loss": metrics['train_loss']*1.0/metrics['train_total']
                })
                
                communication_time, computation_time = time_evaluate(args, rank, model)
                client_round_time = max(client_round_time, communication_time + computation_time)
                
                if len(self.clients.keys()) > self.args.client_pool_cache_size:
                    removed_key = random.choice(list(self.clients.keys()))
                    del self.clients[removed_key]
                    self.logger.info(f"remove Client {removed_key} from clients")

                self.logger.info(f"[{round}] {rank_index+1} / {len(train_res_list)} / {self.args.client_num_per_round}, {len(self.clients)} / {self.args.client_pool_cache_size}")

            if self.args.computation_time_evaluate:
                end_time = time()

                print(
                    "total_time", end_time-start_time,
                    "client_number", self.args.client_num_per_round,
                    "local step", self.args.local_steps,
                    "step time", (end_time-start_time) / (self.args.client_num_per_round * self.args.local_steps)
                )
                self.logger.info(f"round time list: {round_time_list}, avg: {(sum(round_time_list)-max(round_time_list)-min(round_time_list))/(len(round_time_list)-2)}, {sum(round_time_list)/len(round_time_list)}")
                if round == 0:
                    exit(0)
                else:
                    continue

            lr_scheduler.step()
            self.writter.add_scalar("lr", self.args.lr, round)
            self.args.lr = lr_scheduler.get_lr()[0]
            
            round_time = client_round_time
            total_simulated_time += round_time
            self.writter.add_scalar("round_time", round_time, round)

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

                global_lora = FedAvg(local_lora_list, logger)
                
                self.put_lora_parameters(global_lora, model, selected_modules)
            else:
                self.logger.info("No qualified update. Only log train acc.")

            if self.args.watch_param:
                ep_ret = watcher.watch(deepcopy(model), selected_layer_indices)
                self.logger.info(f"effective perturbation for each transformer in {round} {ep_ret}")
                
                watcher.tensorboard_logger(self.writter, round, train_acc, ep_ret)
                
            del global_lora, local_lora_list, train_res_list
            model.cpu()
            eval_model = deepcopy(model)
            eval_gpu_id = self.args.eval_gpu_id
            eval_device = torch.device(f"cuda:{eval_gpu_id}")
            self.logger.info(f"eval_device {eval_device}")
            if self.args.test_interval != 0 and round % self.args.test_interval == 0:
                self.save_lora_checkpoint(round, model, "ffalora")
                if self.test_thread is not None:
                    self.test_thread.join()
                self.test_thread = threading.Thread(target=self.test, args=(round, eval_model, eval_device, train_acc, train_loss, total_simulated_time))
                self.test_thread.start()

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
