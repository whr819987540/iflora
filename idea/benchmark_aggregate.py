import torch
import time
import numpy as np

def benchmark_matrix_multiplication(num_groups=10, num_runs=5):
    device = torch.device('cuda:5' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    if device.type == 'cuda':
        print(f"GPU型号: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

    m, k, n = 3072, 32, 3072

    if device.type == 'cuda':
        print("预热GPU...")
        warm_up_a = torch.randn(m, k, device=device)
        warm_up_b = torch.randn(k, n, device=device)
        for _ in range(10):
            _ = torch.matmul(warm_up_a, warm_up_b)
        torch.cuda.synchronize()

    all_times = []
    all_results = []
    
    print(f"\n开始基准测试...")
    print(f"矩阵维度: {m}×{k} @ {k}×{n} = {m}×{n}")
    print(f"测试组数: {num_groups}")
    print(f"重复次数: {num_runs}")
    print("-" * 50)
    
    for run in range(num_runs):
        print(f"\n第 {run+1} 次运行:")

        matrices_a = [torch.randn(m, k, device=device) for _ in range(num_groups)]
        matrices_b = [torch.randn(k, n, device=device) for _ in range(num_groups)]

        start_time = time.time()

        results = []
        for i in range(num_groups):
            result = torch.matmul(matrices_a[i], matrices_b[i])
            results.append(result)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        avg_result = torch.stack(results).mean(dim=0)

        if device.type == 'cuda':
            torch.cuda.synchronize()

        end_time = time.time()
        
        elapsed_time = end_time - start_time
        all_times.append(elapsed_time)
        all_results.append(avg_result)
        
        print(elapsed_time)
        print(f"  执行时间: {elapsed_time*1000:.4f} ms")
        print(f"  平均结果矩阵形状: {avg_result.shape}")
        print(f"  平均结果矩阵范数: {torch.norm(avg_result).item():.4f}")

        if device.type == 'cuda':
            memory_used = torch.cuda.memory_allocated() / 1024**3
            memory_cached = torch.cuda.memory_reserved() / 1024**3
            print(f"  GPU内存使用: {memory_used:.2f} GB (缓存: {memory_cached:.2f} GB)")

    times_array = np.array(all_times)
    mean_time = np.mean(times_array)
    std_time = np.std(times_array)
    min_time = np.min(times_array)
    max_time = np.max(times_array)
    
    print("\n" + "=" * 50)
    print("基准测试结果统计:")
    print(f"平均执行时间: {mean_time:.6f} ± {std_time:.4f} 秒")
    print(f"最快时间: {min_time:.6f} 秒")
    print(f"最慢时间: {max_time:.6f} 秒")

    total_ops = num_groups * m * n * k * 2  
    avg_gflops = (total_ops / mean_time) / 1e9
    print(f"平均性能: {avg_gflops:.2f} GFLOPS")

    if device.type == 'cuda':
        total_memory = num_groups * (m * k + k * n + m * n) * 4  
        avg_bandwidth = (total_memory / mean_time) / 1e9
        print(f"平均内存带宽: {avg_bandwidth:.2f} GB/s")
    
    return all_times, all_results

def detailed_benchmark():

    print("PyTorch 矩阵乘法基准测试")
    print("=" * 50)

    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"cuDNN版本: {torch.backends.cudnn.version()}")
    print(f"CPU线程数: {torch.get_num_threads()}")

    times, results = benchmark_matrix_multiplication(num_groups=10, num_runs=5)

    print("\n验证结果一致性:")
    if len(results) > 1:
        diff = torch.norm(results[0] - results[1]).item()
        print(f"前两次运行结果差异: {diff:.6f}")
    
    return times, results

if __name__ == "__main__":
    
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)

    times, results = detailed_benchmark()
    