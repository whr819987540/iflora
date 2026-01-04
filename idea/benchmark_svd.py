import torch
from time import time
from threading import Thread
import queue

num_gpus = torch.cuda.device_count()
print(f"Available GPUs: {num_gpus}")

model = "llama3.2"

if model == "llama3.2":
    L = 28
    shapes = {
        "q": (3072, 3072),
        "k": (3072, 1024),
        "v": (3072, 1024),
        "o": (3072, 3072),
    }
elif model == "bert-large-uncased":
    L = 24
    shapes = {
        "q": (1024, 1024),
        "k": (1024, 1024),
        "v": (1024, 1024),
        "o": (1024, 1024),
    }
else:
    raise ValueError

def compute_svd_on_gpu(gpu_id, layer_indices, matrices, results_queue):
    
    torch.cuda.set_device(gpu_id)
    
    for layer_idx in layer_indices:
        layer_matrices = matrices[layer_idx]
        layer_results = []
        
        for matrix in layer_matrices:
            
            matrix_gpu = matrix.to(f'cuda:{gpu_id}')
            
            u, s, vh = torch.linalg.svd(matrix_gpu, full_matrices=False)
            layer_results.append((u, s, vh))

        results_queue.put((layer_idx, layer_results))

    torch.cuda.synchronize(gpu_id)

def multi_gpu_svd_threading():
    
    print("=== Multi-GPU SVD with Threading ===")

    matrices = {}
    for i in range(L):
        layer = []
        for key, shape in shapes.items():
            layer.append(torch.randn(shape[0], shape[1]))  
        matrices[i] = layer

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
    for gpu_id, layer_indices in enumerate(gpu_assignments):
        print(f"GPU {gpu_id}: layers {layer_indices}")

    results_queue = queue.Queue()

    start_time = time()

    threads = []
    for gpu_id, layer_indices in enumerate(gpu_assignments):
        if layer_indices:  
            thread = Thread(
                target=compute_svd_on_gpu,
                args=(gpu_id, layer_indices, matrices, results_queue)
            )
            threads.append(thread)
            thread.start()

    for thread in threads:
        thread.join()
    
    end_time = time()

    results = {}
    while not results_queue.empty():
        layer_idx, layer_results = results_queue.get()
        results[layer_idx] = layer_results
    
    print(f"Multi-GPU SVD computation completed: {end_time - start_time:.4f} seconds")
    print(f"Processed {len(results)} layers")
    
    return results

def single_gpu_svd_baseline(gpu_id):
    
    print("\n=== Single GPU Baseline ===")
    
    matrices = {}
    for i in range(L):
        layer = []
        for key, shape in shapes.items():
            layer.append(torch.randn(shape[0], shape[1], device='cuda:0'))
        matrices[i] = layer
    
    torch.cuda.synchronize()
    start_time = time()
    
    for layer in matrices.values():
        for matrix in layer:
            torch.linalg.svd(matrix, full_matrices=False)
    
    torch.cuda.synchronize()
    end_time = time()
    print(f"Single GPU SVD computation completed: {end_time - start_time:.4f} seconds")

def optimized_multi_gpu_svd():
    
    print("\n=== Optimized Multi-GPU SVD ===")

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

    def create_matrices_on_gpu(gpu_id, layer_indices, results_queue):
        torch.cuda.set_device(gpu_id)
        
        gpu_matrices = {}
        for layer_idx in layer_indices:
            layer = []
            for key, shape in shapes.items():
                layer.append(torch.randn(shape[0], shape[1], device=f'cuda:{gpu_id}'))
            gpu_matrices[layer_idx] = layer

        for layer_idx, layer_matrices in gpu_matrices.items():
            layer_results = []
            for matrix in layer_matrices:
                u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
                layer_results.append((u, s, vh))
            results_queue.put((layer_idx, layer_results))
        
        torch.cuda.synchronize(gpu_id)

    results_queue = queue.Queue()

    start_time = time()

    threads = []
    for gpu_id, layer_indices in enumerate(gpu_assignments):
        if layer_indices:
            thread = Thread(
                target=create_matrices_on_gpu,
                args=(gpu_id, layer_indices, results_queue)
            )
            threads.append(thread)
            thread.start()

    for thread in threads:
        thread.join()
    
    end_time = time()

    results = {}
    while not results_queue.empty():
        layer_idx, layer_results = results_queue.get()
        results[layer_idx] = layer_results
    
    print(f"Optimized Multi-GPU SVD completed: {end_time - start_time:.4f} seconds")
    print(f"Processed {len(results)} layers")
    
    return results

if __name__ == "__main__":
    gpu_id = None
    gpu_id = 4
    if gpu_id is None and num_gpus > 1:
        
        multi_gpu_results = multi_gpu_svd_threading()

        optimized_results = optimized_multi_gpu_svd()

        single_gpu_svd_baseline(gpu_id)

        print("\n=== Performance Summary ===")
        print("For detailed timing, see individual test results above.")
        
    else:
        print("Only one GPU available, running single GPU version...")
        single_gpu_svd_baseline(gpu_id)
