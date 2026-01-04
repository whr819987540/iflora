import torch
from time import time
from threading import Thread
import queue

def efficient_gram_schmidt(matrix):
    Q, _ = torch.linalg.qr(matrix, mode='reduced')
    return Q

def get_delta_w_res(A_list, B_list, A_global, B_global):
    term1 = torch.mean(torch.stack([b @ a for b, a in zip(B_list, A_list)]), dim=0)
    term2 = B_global @ A_global
    Delta_W_res = term1 - term2
    
    return Delta_W_res

def decompose_delta_w_res_via_gram_schmidt(Delta_W_res, B_stack):
    U = efficient_gram_schmidt(B_stack)
    V = U.T @ Delta_W_res
    return U, V

def decompose_delta_w_res_via_gram_schmidt(Delta_W_res):
    
    Q, R = torch.linalg.qr(Delta_W_res, mode='reduced')
    return Q, R  

num_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_gpus}")

model_type = "llama3.2"  
model_type = "bert-large-uncased"
lora_rank = 32           
num_samples = 10          

if model_type == "llama3.2":
    L = 28  
    
    shapes = {
        "q": (3072, 3072),
        "k": (1024, 3072), 
        "v": (1024, 3072),
        "o": (3072, 3072),
    }
elif model_type == "bert-large-uncased":
    L = 24
    shapes = {
        "q": (1024, 1024),
        "k": (1024, 1024),
        "v": (1024, 1024),
        "o": (1024, 1024),
    }
else:
    raise ValueError("Unknown model type")

def generate_mock_data(d_out, d_in, rank, samples, device):
    A_list = [torch.randn(rank, d_in, device=device) for _ in range(samples)]
    B_list = [torch.randn(d_out, rank, device=device) for _ in range(samples)]
    
    A_global = torch.randn(rank, d_in, device=device)
    B_global = torch.randn(d_out, rank, device=device)

    B_stack = torch.cat(B_list, dim=1)
    
    return A_list, B_list, A_global, B_global, B_stack

def run_computation_on_gpu(gpu_id, layer_indices, results_queue):
    
    torch.cuda.set_device(gpu_id)
    device = f'cuda:{gpu_id}'
    
    local_results = {}

    for layer_idx in layer_indices:
        layer_res = {}
        for key, shape in shapes.items():
            d_out, d_in = shape

            A_list, B_list, A_global, B_global, B_stack = generate_mock_data(
                d_out, d_in, lora_rank, num_samples, device
            )

            delta_w = get_delta_w_res(A_list, B_list, A_global, B_global)

            U, V = decompose_delta_w_res_via_gram_schmidt(delta_w, B_stack)

            layer_res[key] = (U.shape, V.shape)

            del delta_w, U, V, A_list, B_list, B_stack
            
        local_results[layer_idx] = layer_res
    
    torch.cuda.synchronize(gpu_id)
    results_queue.put(local_results)

def optimized_multi_gpu_gram_schmidt():
    
    print("\n=== Optimized Multi-GPU Gram-Schmidt Benchmark ===")

    layers_per_gpu = L // num_gpus
    remaining_layers = L % num_gpus
    
    gpu_assignments = []
    start_idx = 0
    for gpu_id in range(num_gpus):
        end_idx = start_idx + layers_per_gpu
        if gpu_id < remaining_layers:
            end_idx += 1
        gpu_assignments.append(list(range(start_idx, end_idx)))
        start_idx = end_idx

    print("Layer assignments per GPU:")
    for gpu_id, idxs in enumerate(gpu_assignments):
        print(f"GPU {gpu_id}: {len(idxs)} layers")

    results_queue = queue.Queue()
    
    torch.cuda.synchronize()
    start_time = time()
    
    threads = []
    for gpu_id, layer_indices in enumerate(gpu_assignments):
        if layer_indices:
            t = Thread(
                target=run_computation_on_gpu,
                args=(gpu_id, layer_indices, results_queue)
            )
            threads.append(t)
            t.start()
            
    for t in threads:
        t.join()
        
    end_time = time()

    total_layers_processed = 0
    while not results_queue.empty():
        res = results_queue.get()
        total_layers_processed += len(res)
        
    print(f"Multi-GPU computation completed: {end_time - start_time:.4f} seconds")
    print(f"Total layers processed: {total_layers_processed}")
    return end_time - start_time

def single_gpu_baseline(gpu_id):
    
    print("\n=== Single GPU Baseline ===")

    matrices = {}
    for layer_index in range(L):
        matrices[layer_index] = {}
        for lora_ft_part, shape in shapes.items():
            A_list, B_list, A_global, B_global, B_stack = generate_mock_data(shape[0], shape[1], lora_rank, num_samples, device=f'cuda:{gpu_id}')
            matrices[layer_index][lora_ft_part] =[A_list, B_list, A_global, B_global, B_stack] 
    
    torch.cuda.synchronize()
    start_time = time()

    for layer_index in range(L):
        torch.cuda.set_device(gpu_id)
        device = f'cuda:{gpu_id}'
        layer_res = {}
        for key, shape in shapes.items():
            d_out, d_in = shape

            A_list, B_list, A_global, B_global, B_stack = matrices[layer_index][key]

            delta_w = get_delta_w_res(A_list, B_list, A_global, B_global)

            U, V = decompose_delta_w_res_via_gram_schmidt(delta_w)

            layer_res[key] = (U.shape, V.shape)

            del delta_w, U, V, A_list, B_list, B_stack
            
    torch.cuda.synchronize()
    end_time = time()
    
    print(f"Single GPU computation completed: {end_time - start_time:.4f} seconds")
    return end_time - start_time

if __name__ == "__main__":
    print(f"Benchmarking Model: {model_type}")
    print(f"Config: Rank={lora_rank}, Samples={num_samples}")

    gpu_id = 4
    t_single = single_gpu_baseline(gpu_id)
