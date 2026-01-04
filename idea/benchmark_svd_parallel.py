import numpy as np
import cupy as cp
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from typing import Tuple, List
import os
import warnings
warnings.filterwarnings('ignore')

class MultiGPUSVD:

    def __init__(self, num_gpus: int = None):
        self.num_gpus = num_gpus or cp.cuda.runtime.getDeviceCount()
        self.device_list = list(range(self.num_gpus))
        print(f"检测到 {self.num_gpus} 个GPU设备")
    
    def single_gpu_svd(self, matrix: np.ndarray, gpu_id: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        
        with cp.cuda.Device(gpu_id):
            
            gpu_matrix = cp.asarray(matrix)

            start_time = time.time()
            U, S, Vt = cp.linalg.svd(gpu_matrix, full_matrices=False)
            cp.cuda.Device().synchronize()
            end_time = time.time()

            U_cpu = cp.asnumpy(U)
            S_cpu = cp.asnumpy(S)
            Vt_cpu = cp.asnumpy(Vt)
            
            return U_cpu, S_cpu, Vt_cpu, end_time - start_time
    
    def multi_gpu_svd_row_parallel(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        
        m, n = matrix.shape

        row_chunks = np.array_split(matrix, self.num_gpus, axis=0)

        gpu_results = []
        
        start_time = time.time()

        for gpu_id, chunk in enumerate(row_chunks):
            with cp.cuda.Device(gpu_id):
                gpu_chunk = cp.asarray(chunk)
                U_local, S_local, Vt_local = cp.linalg.svd(gpu_chunk, full_matrices=False)

                gpu_results.append({
                    'U': cp.asnumpy(U_local),
                    'S': cp.asnumpy(S_local),
                    'Vt': cp.asnumpy(Vt_local),
                    'chunk_size': chunk.shape[0]
                })

        for gpu_id in range(self.num_gpus):
            with cp.cuda.Device(gpu_id):
                cp.cuda.Device().synchronize()

        U_merged, S_merged, Vt_merged = self._merge_row_parallel_results(gpu_results, matrix.shape)
        
        end_time = time.time()
        
        return U_merged, S_merged, Vt_merged, end_time - start_time
    
    def multi_gpu_svd_gramian_method(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        
        m, n = matrix.shape
        
        start_time = time.time()

        row_chunks = np.array_split(matrix, self.num_gpus, axis=0)

        gramian_parts = []
        for gpu_id, chunk in enumerate(row_chunks):
            with cp.cuda.Device(gpu_id):
                gpu_chunk = cp.asarray(chunk)
                
                gramian_part = cp.dot(gpu_chunk.T, gpu_chunk)
                gramian_parts.append(cp.asnumpy(gramian_part))

        for gpu_id in range(self.num_gpus):
            with cp.cuda.Device(gpu_id):
                cp.cuda.Device().synchronize()

        gramian_matrix = np.sum(gramian_parts, axis=0)

        with cp.cuda.Device(0):
            gpu_gramian = cp.asarray(gramian_matrix)
            eigenvals, eigenvecs = cp.linalg.eigh(gpu_gramian)

            idx = cp.argsort(eigenvals)[::-1]
            eigenvals = eigenvals[idx]
            eigenvecs = eigenvecs[:, idx]

            S = cp.sqrt(cp.maximum(eigenvals, 0))
            Vt = eigenvecs.T

            gpu_matrix = cp.asarray(matrix)
            U = cp.dot(gpu_matrix, eigenvecs) / S[cp.newaxis, :]

            valid_idx = S > 1e-10
            S = S[valid_idx]
            U = U[:, valid_idx]
            Vt = Vt[valid_idx, :]

            U_cpu = cp.asnumpy(U)
            S_cpu = cp.asnumpy(S)
            Vt_cpu = cp.asnumpy(Vt)
            
            cp.cuda.Device().synchronize()
        
        end_time = time.time()
        
        return U_cpu, S_cpu, Vt_cpu, end_time - start_time
    
    def _merge_row_parallel_results(self, gpu_results: List[dict], original_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        U_parts = []
        S_parts = []
        Vt_parts = []
        
        for result in gpu_results:
            U_parts.append(result['U'])
            S_parts.append(result['S'])
            Vt_parts.append(result['Vt'])

        U_merged = np.vstack(U_parts)

        S_merged = S_parts[0]
        Vt_merged = Vt_parts[0]
        
        return U_merged, S_merged, Vt_merged
    
    def verify_svd_correctness(self, original_matrix: np.ndarray, U: np.ndarray, S: np.ndarray, Vt: np.ndarray) -> dict:

        reconstructed = U @ np.diag(S) @ Vt

        reconstruction_error = np.linalg.norm(original_matrix - reconstructed, 'fro')
        relative_error = reconstruction_error / np.linalg.norm(original_matrix, 'fro')

        U_orthogonal_error = np.linalg.norm(U.T @ U - np.eye(U.shape[1]), 'fro')
        Vt_orthogonal_error = np.linalg.norm(Vt @ Vt.T - np.eye(Vt.shape[0]), 'fro')

        is_sorted = np.all(S[:-1] >= S[1:])
        
        return {
            'reconstruction_error': reconstruction_error,
            'relative_error': relative_error,
            'U_orthogonal_error': U_orthogonal_error,
            'Vt_orthogonal_error': Vt_orthogonal_error,
            'singular_values_sorted': is_sorted,
            'num_singular_values': len(S)
        }

def run_comprehensive_test():

    test_sizes = [
        (1000, 500),
        (2000, 1000),
        (4000, 2000),
        (8000, 4000)
    ]
    
    print("="*80)
    print("多GPU并行SVD分解性能测试")
    print("="*80)
    
    for m, n in test_sizes:
        print(f"\n测试矩阵大小: {m} × {n}")
        print("-" * 50)

        np.random.seed(42)
        matrix = np.random.randn(m, n).astype(np.float32)

        svd_calculator = MultiGPUSVD()

        print("1. 单GPU SVD分解...")
        U_single, S_single, Vt_single, time_single = svd_calculator.single_gpu_svd(matrix)
        print(f"   单GPU时间: {time_single:.4f}s")

        print("2. 多GPU行并行SVD分解...")
        U_row_parallel, S_row_parallel, Vt_row_parallel, time_row_parallel = svd_calculator.multi_gpu_svd_row_parallel(matrix)
        print(f"   多GPU行并行时间: {time_row_parallel:.4f}s")

        print("3. 多GPU Gramian方法SVD分解...")
        U_gramian, S_gramian, Vt_gramian, time_gramian = svd_calculator.multi_gpu_svd_gramian_method(matrix)
        print(f"   多GPU Gramian方法时间: {time_gramian:.4f}s")

        print("\n性能对比:")
        print(f"   行并行加速比: {time_single/time_row_parallel:.2f}x")
        print(f"   Gramian方法加速比: {time_single/time_gramian:.2f}x")

        print("\n正确性验证:")

        single_gpu_metrics = svd_calculator.verify_svd_correctness(matrix, U_single, S_single, Vt_single)
        print(f"   单GPU相对误差: {single_gpu_metrics['relative_error']:.2e}")

        gramian_metrics = svd_calculator.verify_svd_correctness(matrix, U_gramian, S_gramian, Vt_gramian)
        print(f"   Gramian方法相对误差: {gramian_metrics['relative_error']:.2e}")

        singular_value_diff = np.linalg.norm(S_single[:len(S_gramian)] - S_gramian) / np.linalg.norm(S_single[:len(S_gramian)])
        print(f"   奇异值差异: {singular_value_diff:.2e}")

        print(f"\n内存使用:")
        print(f"   原始矩阵: {matrix.nbytes / 1024**2:.1f} MB")
        print(f"   SVD结果总大小: {(U_single.nbytes + S_single.nbytes + Vt_single.nbytes) / 1024**2:.1f} MB")

def benchmark_scalability():
    
    print("\n" + "="*80)
    print("多GPU扩展性测试")
    print("="*80)

    m, n = 6000, 3000
    matrix = np.random.randn(m, n).astype(np.float32)
    
    max_gpus = cp.cuda.runtime.getDeviceCount()
    
    print(f"测试矩阵大小: {m} × {n}")
    print(f"最大GPU数量: {max_gpus}")
    print("-" * 50)
    
    results = []
    
    for num_gpus in range(1, max_gpus + 1):
        svd_calculator = MultiGPUSVD(num_gpus)

        _, _, _, time_gramian = svd_calculator.multi_gpu_svd_gramian_method(matrix)
        
        results.append({
            'num_gpus': num_gpus,
            'time': time_gramian,
            'speedup': results[0]['time'] / time_gramian if results else 1.0
        })
        
        print(f"GPU数量: {num_gpus}, 时间: {time_gramian:.4f}s, 加速比: {results[-1]['speedup']:.2f}x")

    print("\n并行效率分析:")
    for i, result in enumerate(results):
        if i == 0:
            continue
        efficiency = result['speedup'] / result['num_gpus']
        print(f"  {result['num_gpus']} GPU效率: {efficiency:.2f}")

if __name__ == "__main__":
    try:
        
        if not cp.cuda.is_available():
            print("错误: 未检测到CUDA支持")
            exit(1)
        
        num_gpus = cp.cuda.runtime.getDeviceCount()
        if num_gpus < 2:
            print("警告: 检测到少于2个GPU，多GPU测试可能无法充分展示性能")
        
        print(f"检测到 {num_gpus} 个GPU设备")

        run_comprehensive_test()

        if num_gpus > 1:
            benchmark_scalability()
        
        print("\n" + "="*80)
        print("测试完成！")
        print("="*80)
        
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
