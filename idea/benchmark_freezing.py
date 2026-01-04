import torch
from time import perf_counter
from threading import Thread
import queue

import torch
from typing import Dict, Tuple, Literal, Union

TensorPair = Tuple[torch.Tensor, torch.Tensor]          
LayerDict  = Dict[str, TensorPair]                      
ClientDict = Dict[int, LayerDict]                       
RoundDict  = Dict[int, ClientDict]                      
LoraState  = Dict[int, RoundDict]                       

num_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_gpus}")
unit = "GB"

model = "llama3.2"
model = "bert-large-uncased"
lora_rank = 7
rounds = 20
clients = 10
device = "cuda:5" if torch.cuda.is_available() else "cpu"

if model == "llama3.2":
    layers = 28
    shapes = {
        "q": (3072, 3072),
        "k": (3072, 1024),
        "v": (3072, 1024),
        "o": (3072, 3072),
    }
elif model == "bert-large-uncased":
    layers = 24
    shapes = {
        "q": (1024, 1024),
        "k": (1024, 1024),
        "v": (1024, 1024),
        "o": (1024, 1024),
    }
else:
    raise ValueError

def sizeof_lora_state(
    state: LoraState,
    return_unit: Literal["B", "KB", "MB", "GB"] = "MB"
) -> Union[int, float]:
    total_bytes = 0
    for round_dict in state.values():
        for client_dict in round_dict.values():
            for layer_dict in client_dict.values():
                for tensor_pair in layer_dict.values():
                    for t in tensor_pair:               
                        total_bytes += t.numel() * t.element_size()

    div = {
        "B": 1,
        "KB": 1024,
        "MB": 1024 ** 2,
        "GB": 1024 ** 3,
    }[return_unit.upper()]

    return total_bytes / div

def lora_bytes():
    round_client_layer_type_lora_modules = {}
    for round in range(1):
        round_client_layer_type_lora_modules[round] = {}
        for client in range(1):
            round_client_layer_type_lora_modules[round][client] = {}
            for layer in range(1):
                round_client_layer_type_lora_modules[round][client][layer] = {}
                for layer_type in shapes.keys():
                    round_client_layer_type_lora_modules[round][client][layer][layer_type] = (
                        torch.randn((shapes[layer_type][0], lora_rank), device=device),
                        torch.randn((lora_rank, shapes[layer_type][1]), device=device)
                    )

    lora_bytes = sizeof_lora_state(round_client_layer_type_lora_modules, return_unit=unit) * rounds * clients * layers
    print(f"LoRA state size: {lora_bytes:.2f} {unit}")

lora_bytes()

def lora_compute_time():
    round_client_layer_type_lora_modules = {}
    for round in range(rounds):
        round_client_layer_type_lora_modules[round] = {}
        for client in range(clients):
            round_client_layer_type_lora_modules[round][client] = {}
            for layer in range(1):
                round_client_layer_type_lora_modules[round][client][layer] = {}
                for layer_type in shapes.keys():
                    round_client_layer_type_lora_modules[round][client][layer][layer_type] = (
                        torch.randn((shapes[layer_type][0], lora_rank), device=device),
                        torch.randn((lora_rank, shapes[layer_type][1]), device=device)
                    )
    
    torch.cuda.synchronize()
    start_time = perf_counter()
    for layer_type in shapes.keys():
        for layer in range(1):
            aggregated_weight_list = []
            for round in range(rounds):
                
                weight_list = []
                for client in range(clients):
                    A, B = round_client_layer_type_lora_modules[round][client][layer][layer_type]
                    weight_list.append(torch.matmul(A, B))
                aggregated_weight_list.append(torch.mean(torch.stack(weight_list, dim=0), dim=0))
            aggregated_weight_list = torch.stack(aggregated_weight_list, dim=0)
            torch.norm(aggregated_weight_list[1:] - aggregated_weight_list[:-1], dim=1)

    torch.cuda.synchronize()
    end_time = perf_counter()
    consumed_time = (end_time - start_time) * layers
    print(f"LoRA compute time: {consumed_time:.2f} seconds")
    
    return consumed_time

consumed_time_list = []
for i in range(10):
    consumed_time_list.append(lora_compute_time())
consumed_time_list = consumed_time_list[1:]
consumed_time_list = torch.tensor(consumed_time_list, device=device) / 6 * 1000 
print(f"LoRA compute time: {consumed_time_list}")
print(f"Average LoRA compute time: {consumed_time_list.mean():.2f} ms, std: {consumed_time_list.std():.2f} ms")

def weight_bytes():

    round_client_layer_type_weight_modules = {}
    for round in range(1):
        round_client_layer_type_weight_modules[round] = {}
        for client in range(1):
            round_client_layer_type_weight_modules[round][client] = {}
            for layer in range(1):
                round_client_layer_type_weight_modules[round][client][layer] = {}
                for layer_type in shapes.keys():
                    round_client_layer_type_weight_modules[round][client][layer][layer_type] = (
                        torch.randn(shapes[layer_type], device=device),
                    )
    weight_bytes = sizeof_lora_state(round_client_layer_type_weight_modules, return_unit=unit) * rounds * clients * layers
    print(f"Weight state size: {weight_bytes:.2f} {unit}")

weight_bytes()

def weight_compute_time():
    round_client_layer_type_weight_modules = {}
    for round in range(rounds):
        round_client_layer_type_weight_modules[round] = {}
        for client in range(clients):
            round_client_layer_type_weight_modules[round][client] = {}
            for layer in range(1):
                round_client_layer_type_weight_modules[round][client][layer] = {}
                for layer_type in shapes.keys():
                    round_client_layer_type_weight_modules[round][client][layer][layer_type] = (
                        torch.randn(shapes[layer_type], device=device),
                    )
    
    torch.cuda.synchronize()
    start_time = perf_counter()
    for layer_type in shapes.keys():
        for layer in range(1):
            aggregated_weight_list = []
            for round in range(rounds):
                
                weight_list = []
                for client in range(clients):
                    W, = round_client_layer_type_weight_modules[round][client][layer][layer_type]
                    weight_list.append(W)
                aggregated_weight_list.append(torch.mean(torch.stack(weight_list, dim=0), dim=0))
            aggregated_weight_list = torch.stack(aggregated_weight_list, dim=0)
            torch.norm(aggregated_weight_list[1:] - aggregated_weight_list[:-1], dim=1)

    torch.cuda.synchronize()
    end_time = perf_counter()
    consumed_time = (end_time - start_time) * layers
    print(f"Weight compute time: {consumed_time:.2f} seconds")
    
    return consumed_time

for i in range(10):
    weight_compute_time()
consumed_time_list = []
for i in range(10):
    consumed_time_list.append(weight_compute_time())
consumed_time_list = torch.tensor(consumed_time_list, device=device) / 6 * 1000 
print(f"Weight compute time: {consumed_time_list}")
print(f"Average Weight compute time: {consumed_time_list.mean():.2f} ms, std: {consumed_time_list.std():.2f} ms")
