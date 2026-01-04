import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
import re
import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import seaborn as sns
import pickle
import hashlib
import json

L = 28
rounds_interval = 4 * 10
rounds_interval = 7

def parse_filename(filename):
    """
    Parse filename to extract model info and round number
    Example: lora_checkpoint_central_squad2.0_Llama-3.2-3B-Instruct_300.pt
    """
    pattern = r'(.+)_(\d+)\.pt$'
    match = re.search(pattern, filename)
    if match:
        base_name = match.group(1)
        round_num = int(match.group(2))
        return base_name, round_num
    return None, None

def extract_layer_matrix_info(param_name):
    """
    Extract layer number and matrix type from parameter name
    Example: model.layers.0.self_attn.q_proj.lora_A.weight -> (0, 'q')
             model.layers.5.self_attn.k_proj.lora_B.weight -> (5, 'k')
    """
    
    patterns = [
        r'layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_([AB])\.default.weight',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, param_name)
        if match:
            layer_num = int(match.group(1))
            matrix_type = match.group(2).lower()
            lora_type = match.group(3)
            return layer_num, matrix_type, lora_type
    
    return None, None, None

def get_lora_matrices(params, layer_num, matrix_type):
    """
    Get lora_A and lora_B matrices for specified layer and matrix type
    """
    lora_a = params[f'base_model.model.model.layers.{layer_num}.self_attn.{matrix_type}_proj.lora_A.default.weight']
    lora_b = params[f'base_model.model.model.layers.{layer_num}.self_attn.{matrix_type}_proj.lora_B.default.weight']
    
    return lora_a, lora_b

def calculate_lora_product_change(prev_params, curr_params, layer_num, matrix_type):
    """
    Calculate the change in LoRA matrix product (lora_B * lora_A)
    Returns change in units of 1e-6
    """
    
    prev_lora_a, prev_lora_b = get_lora_matrices(prev_params, layer_num, matrix_type)

    curr_lora_a, curr_lora_b = get_lora_matrices(curr_params, layer_num, matrix_type)
    
    if (prev_lora_a is None or prev_lora_b is None or 
        curr_lora_a is None or curr_lora_b is None):
        return 0.0
    
    try:
        
        prev_weight = torch.matmul(prev_lora_b, prev_lora_a)

        curr_weight = torch.matmul(curr_lora_b, curr_lora_a)

        weight_diff = curr_weight - prev_weight

        change = torch.norm(weight_diff, p='fro').item()

        total_elements = curr_weight.numel()
        normalized_change = change / np.sqrt(total_elements)

        normalized_change_1e6 = normalized_change * 1e6
        
        return normalized_change_1e6
        
    except Exception as e:
        print(f"Error calculating matrix product change (Layer {layer_num}, {matrix_type}): {e}")
        return 0.0

def get_cache_key(log_dir, pt_files):
    """
    Generate a unique cache key based on log directory and files
    """
    
    files_info = []
    for filename in sorted(pt_files):
        filepath = os.path.join(log_dir, filename)
        if os.path.exists(filepath):
            mtime = os.path.getmtime(filepath)
            size = os.path.getsize(filepath)
            files_info.append(f"{filename}:{mtime}:{size}")

    cache_string = f"{log_dir}:{L}:" + "|".join(files_info)
    cache_key = hashlib.md5(cache_string.encode()).hexdigest()
    return cache_key

def get_cache_path(log_dir, cache_key):
    """
    Get the cache file path
    """
    cache_filename = f"lora_analysis_cache_{cache_key}.pkl"
    return os.path.join(log_dir, cache_filename)

def save_results_to_cache(log_dir, cache_key, results):
    """
    Save analysis results to cache
    """
    cache_path = get_cache_path(log_dir, cache_key)
    try:
        with open(cache_path, 'wb') as f:
            pickle.dump(results, f)
        print(f"Results cached to: {cache_path}")

        summary_path = cache_path.replace('.pkl', '_summary.json')
        summary = {
            'cache_key': cache_key,
            'models': list(results.keys()),
            'total_models': len(results),
            'creation_time': str(os.path.getctime(cache_path)) if os.path.exists(cache_path) else None
        }
        
        for model_name, data in results.items():
            summary[f'{model_name}_rounds'] = data['rounds']
            summary[f'{model_name}_layers'] = len(data['matrix_changes'])
        
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Cache summary saved to: {summary_path}")
        
    except Exception as e:
        print(f"Error saving cache: {e}")

def load_results_from_cache(log_dir, cache_key):
    """
    Load analysis results from cache
    """
    cache_path = get_cache_path(log_dir, cache_key)
    if not os.path.exists(cache_path):
        return None
    
    try:
        with open(cache_path, 'rb') as f:
            results = pickle.load(f)
        print(f"Results loaded from cache: {cache_path}")
        return results
    except Exception as e:
        print(f"Error loading cache: {e}")
        return None

def clean_old_caches(log_dir, keep_recent=5):
    """
    Clean old cache files, keeping only the most recent ones
    """
    try:
        cache_files = [f for f in os.listdir(log_dir) if f.startswith('lora_analysis_cache_') and f.endswith('.pkl')]
        
        if len(cache_files) <= keep_recent:
            return

        cache_files_with_time = []
        for cache_file in cache_files:
            cache_path = os.path.join(log_dir, cache_file)
            mtime = os.path.getmtime(cache_path)
            cache_files_with_time.append((mtime, cache_file))
        
        cache_files_with_time.sort(reverse=True)

        for _, cache_file in cache_files_with_time[keep_recent:]:
            cache_path = os.path.join(log_dir, cache_file)
            summary_path = cache_path.replace('.pkl', '_summary.json')
            
            try:
                os.remove(cache_path)
                if os.path.exists(summary_path):
                    os.remove(summary_path)
                print(f"Removed old cache: {cache_file}")
            except Exception as e:
                print(f"Error removing cache {cache_file}: {e}")
                
    except Exception as e:
        print(f"Error cleaning old caches: {e}")

def analyze_transformer_changes(log_dir):
    """
    Analyze Transformer layer parameter changes with caching - modified to show individual QKVO matrices
    """
    
    pt_files = [f for f in os.listdir(log_dir) if f.endswith('.pt')]
    
    if not pt_files:
        print("No .pt files found in the directory")
        return {}

    cache_key = get_cache_key(log_dir, pt_files)
    print(f"Cache key: {cache_key}")

    cached_results = load_results_from_cache(log_dir, cache_key)
    if cached_results is not None:
        print("Using cached results")
        return cached_results
    
    print("Cache not found or invalid, performing analysis...")

    model_groups = defaultdict(list)
    
    for filename in pt_files:
        base_name, round_num = parse_filename(filename)
        if base_name and round_num is not None:
            model_groups[base_name].append((round_num, filename))
    
    results = {}

    layers_matrices = []
    for layer_num in range(L):
        for matrix_type in ['q', 'k', 'v', 'o']:
            layers_matrices.append((layer_num, matrix_type))

    for model_name, files in model_groups.items():
        
        files.sort(key=lambda x: x[0])
        
        print(f"\nAnalyzing model: {model_name}")
        
        files = [ file for index, file in enumerate(files) if index % rounds_interval == 0][:50]

        rounds = []
        matrix_changes = defaultdict(lambda: defaultdict(list))  
        
        prev_params = None
        
        for round_num, filename in files:
            filepath = os.path.join(log_dir, filename)
            
            try:
                curr_params = torch.load(filepath, map_location='cpu')
                
                if prev_params is not None:
                    rounds.append(round_num)

                    for layer_num, matrix_type in layers_matrices:
                        change = calculate_lora_product_change(
                            prev_params, curr_params, 
                            layer_num, matrix_type
                        )
                        matrix_changes[layer_num][matrix_type].append(change)
                        
                        if change > 0:  
                            print(f"    Layer {layer_num} {matrix_type.upper()} matrix change: {change:.3f} × 1e-6")
                    
                    print(f"  Round {round_num}: Processed {len(layers_matrices)} layer-matrix combinations")
                
                prev_params = curr_params
                
            except Exception as e:
                print(f"  Error loading file {filename}: {e}")
                continue
        
        if rounds:
            results[model_name] = {
                'rounds': rounds,
                'matrix_changes': dict(matrix_changes)
            }

    if results:
        save_results_to_cache(log_dir, cache_key, results)

        clean_old_caches(log_dir)
    
    return results

def setup_log_scale_axis(ax, data_values, axis='y'):
    """
    Setup logarithmic scale for axis with proper handling of zero/negative values
    """
    
    positive_values = [v for v in data_values if v > 0]
    
    if not positive_values:
        return False  
    
    min_val = min(positive_values)
    max_val = max(positive_values)

    if max_val / min_val > 10:  
        if axis == 'y':
            ax.set_yscale('log')
            
            ax.set_ylim(min_val * 0.5, max_val * 2)
        elif axis == 'x':
            ax.set_xscale('log')
            ax.set_xlim(min_val * 0.5, max_val * 2)
        return True
    
    return False

def plot_individual_matrices(results, log_dir, save_prefix="lora_individual_matrices"):
    """
    Plot parameter changes for each individual matrix (Q, K, V, O) in each layer with log scale
    """
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    for model_name, data in results.items():
        rounds = data['rounds']
        matrix_changes = data['matrix_changes']
        
        if not matrix_changes:
            print(f"Model {model_name} has no matrix change data")
            continue

        layer_nums = sorted(matrix_changes.keys())
        matrix_types = ['q', 'k', 'v', 'o']

        for layer_num in layer_nums:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            fig.suptitle(f'{model_name} - Layer {layer_num} Individual Matrix Changes (×1e-6)', fontsize=16)
            
            axes_flat = axes.flatten()
            
            for idx, matrix_type in enumerate(matrix_types):
                ax = axes_flat[idx]
                
                if matrix_type in matrix_changes[layer_num]:
                    changes = matrix_changes[layer_num][matrix_type]
                    
                    non_zero_changes = [c for c in changes if c > 0]
                    
                    ax.plot(rounds, changes, 'o-', linewidth=2, markersize=6, 
                           label=f'{matrix_type.upper()} Matrix')

                    if setup_log_scale_axis(ax, non_zero_changes, 'y'):
                        ax.set_ylabel('Delta (×1e-6) - Log Scale')
                    else:
                        ax.set_ylabel('Delta (×1e-6)')

                    is_log_scale = ax.get_yscale() == 'log'
                    for i, (r, c) in enumerate(zip(rounds, changes)):
                        if not is_log_scale and i % 2 == 0:  
                            ax.annotate(f'{c:.2f}', (r, c), textcoords="offset points", 
                                       xytext=(0,10), ha='center', fontsize=8)
                        elif is_log_scale and c > 0 and i % 3 == 0:  
                            ax.annotate(f'{c:.1f}', (r, c), textcoords="offset points", 
                                       xytext=(0,10), ha='center', fontsize=7)
                else:
                    
                    ax.text(0.5, 0.5, 'No Data', transform=ax.transAxes, 
                           ha='center', va='center', fontsize=12)
                
                ax.set_title(f'{matrix_type.upper()} Matrix')
                ax.set_xlabel('Round')
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()

            save_path = os.path.join(log_dir, f"{save_prefix}_{model_name}_layer{layer_num}_individual.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
            plt.close()  

def plot_matrix_comparison_by_layer(results, log_dir, save_prefix="lora_matrix_comparison"):
    """
    Plot comparison of Q, K, V, O matrices for each layer on the same plot with log scale
    """
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    for model_name, data in results.items():
        rounds = data['rounds']
        matrix_changes = data['matrix_changes']
        
        if not matrix_changes:
            continue
        
        layer_nums = sorted(matrix_changes.keys())
        matrix_types = ['q', 'k', 'v', 'o']
        colors = ['red', 'blue', 'green', 'orange']

        layers_per_fig = 6
        for start_idx in range(0, len(layer_nums), layers_per_fig):
            end_idx = min(start_idx + layers_per_fig, len(layer_nums))
            current_layers = layer_nums[start_idx:end_idx]
            
            n_rows = 2
            n_cols = 3
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 10))
            fig.suptitle(f'{model_name} - Layers {current_layers[0]}-{current_layers[-1]} Matrix Comparison (×1e-6)', 
                        fontsize=16)
            
            axes_flat = axes.flatten()
            
            for idx, layer_num in enumerate(current_layers):
                if idx >= len(axes_flat):
                    break
                    
                ax = axes_flat[idx]

                all_layer_values = []
                for matrix_type in matrix_types:
                    if matrix_type in matrix_changes[layer_num]:
                        all_layer_values.extend([v for v in matrix_changes[layer_num][matrix_type] if v > 0])
                
                for matrix_idx, matrix_type in enumerate(matrix_types):
                    if matrix_type in matrix_changes[layer_num]:
                        changes = matrix_changes[layer_num][matrix_type]
                        ax.plot(rounds, changes, 'o-', linewidth=2, markersize=4, 
                               color=colors[matrix_idx], label=f'{matrix_type.upper()}')

                if setup_log_scale_axis(ax, all_layer_values, 'y'):
                    ax.set_ylabel('Delta (×1e-6) - Log Scale')
                else:
                    ax.set_ylabel('Delta (×1e-6)')
                
                ax.set_title(f'Layer {layer_num}')
                ax.set_xlabel('Round')
                ax.legend()
                ax.grid(True, alpha=0.3)

            for idx in range(len(current_layers), len(axes_flat)):
                axes_flat[idx].set_visible(False)
            
            plt.tight_layout()

            save_path = os.path.join(log_dir, f"{save_prefix}_{model_name}_layers{current_layers[0]}-{current_layers[-1]}_comparison.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
            plt.close()  

def plot_matrix_heatmap(results, log_dir, save_prefix="lora_matrix_heatmap"):
    """
    Plot LoRA weight change heatmap - modified to show individual matrices with log color scale
    """
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    for model_name, data in results.items():
        rounds = data['rounds']
        matrix_changes = data['matrix_changes']
        
        if not matrix_changes:
            continue

        layer_nums = sorted(matrix_changes.keys())
        matrix_types = ['q', 'k', 'v', 'o']

        for round_idx, round_num in enumerate(rounds):
            heatmap_data = np.zeros((len(layer_nums), len(matrix_types)))
            
            for i, layer_num in enumerate(layer_nums):
                for j, matrix_type in enumerate(matrix_types):
                    if matrix_type in matrix_changes[layer_num]:
                        if round_idx < len(matrix_changes[layer_num][matrix_type]):
                            heatmap_data[i, j] = matrix_changes[layer_num][matrix_type][round_idx]

            positive_values = heatmap_data[heatmap_data > 0]
            use_log_norm = len(positive_values) > 0 and np.max(positive_values) / np.min(positive_values) > 10

            plt.figure(figsize=(8, max(6, len(layer_nums) * 0.4)))
            
            if use_log_norm:
                from matplotlib.colors import LogNorm
                
                heatmap_data_log = np.where(heatmap_data <= 0, np.min(positive_values) * 0.1, heatmap_data)
                sns.heatmap(heatmap_data_log, 
                           xticklabels=[f'{t.upper()}' for t in matrix_types],
                           yticklabels=[f'Layer {l}' for l in layer_nums],
                           annot=heatmap_data, fmt='.2f', cmap='YlOrRd',
                           norm=LogNorm(vmin=np.min(positive_values) * 0.1, vmax=np.max(positive_values)),
                           cbar_kws={'label': 'LoRA Weight Change (×1e-6) - Log Scale'})
                title_suffix = '(Log Scale)'
            else:
                sns.heatmap(heatmap_data, 
                           xticklabels=[f'{t.upper()}' for t in matrix_types],
                           yticklabels=[f'Layer {l}' for l in layer_nums],
                           annot=True, fmt='.2f', cmap='YlOrRd',
                           cbar_kws={'label': 'LoRA Weight Change (×1e-6)'})
                title_suffix = ''
            
            plt.title(f'{model_name} - Round {round_num} LoRA Weight Change Heatmap (×1e-6) {title_suffix}')
            plt.xlabel('Matrix Type')
            plt.ylabel('Transformer Layer')

            save_path = os.path.join(log_dir, f"{save_prefix}_{model_name}_round{round_num}_heatmap.png")
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
            plt.close()  

def plot_summary_trends(results, log_dir, save_prefix="lora_summary_individual"):
    """
    Plot overall trend analysis with logarithmic scales where appropriate
    """
    plt.rcParams['font.family'] = 'DejaVu Sans'
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('LoRA Weight Change Analysis Overview (×1e-6)', fontsize=16)

    plot_layers = [0, 1, 2, 14, 15, 25, 26, 27]
    matrix_types = ['q', 'k', 'v', 'o']

    line_styles = ['-', '--', '-.', ':']  

    layer_colors = plt.cm.tab10(np.linspace(0, 1, len(plot_layers)))
    
    for model_name, data in results.items():
        rounds = data['rounds']
        matrix_changes = data['matrix_changes']

        ax1 = axes[0, 0]
        all_values_ax1 = []
        for layer_idx, layer_num in enumerate(plot_layers):
            if layer_num in matrix_changes:
                layer_color = layer_colors[layer_idx]
                for matrix_idx, matrix_type in enumerate(matrix_types):
                    if matrix_type in matrix_changes[layer_num]:
                        changes = matrix_changes[layer_num][matrix_type]
                        all_values_ax1.extend([v for v in changes if v > 0])
                        ax1.plot(rounds, changes,  
                               label=f'L{layer_num}-{matrix_type.upper()}',
                               alpha=0.8, linewidth=2, markersize=4,
                               color=layer_color, linestyle=line_styles[matrix_idx])

        if setup_log_scale_axis(ax1, all_values_ax1, 'y'):
            ax1.set_ylabel('Weight Change (×1e-6) - Log Scale')
        else:
            ax1.set_ylabel('Weight Change (×1e-6)')
        
        ax1.set_title('Representative Layers - Individual Matrices')
        ax1.set_xlabel('Round')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax1.grid(True, alpha=0.3)

        ax2 = axes[0, 1]
        matrix_avg_changes = {mt: [] for mt in matrix_types}
        matrix_colors = ['red', 'blue', 'green', 'orange']
        
        for round_idx in range(len(rounds)):
            for matrix_type in matrix_types:
                round_changes = []
                for layer_num in matrix_changes:
                    if matrix_type in matrix_changes[layer_num]:
                        if round_idx < len(matrix_changes[layer_num][matrix_type]):
                            round_changes.append(matrix_changes[layer_num][matrix_type][round_idx])
                matrix_avg_changes[matrix_type].append(np.mean(round_changes) if round_changes else 0)

        all_avg_values = []
        for changes in matrix_avg_changes.values():
            all_avg_values.extend([v for v in changes if v > 0])
        
        for matrix_idx, matrix_type in enumerate(matrix_types):
            ax2.plot(rounds, matrix_avg_changes[matrix_type], 'o-', 
                    label=f'{matrix_type.upper()} Matrix', linewidth=3, markersize=6,
                    color=matrix_colors[matrix_idx])
        
        if setup_log_scale_axis(ax2, all_avg_values, 'y'):
            ax2.set_ylabel('Average Weight Change (×1e-6) - Log Scale')
        else:
            ax2.set_ylabel('Average Weight Change (×1e-6)')
        
        ax2.set_title('Matrix Type Average Changes')
        ax2.set_xlabel('Round')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        ax3 = axes[1, 0]
        overall_changes = []
        for round_idx in range(len(rounds)):
            round_changes = []
            for layer_num in matrix_changes:
                for matrix_type in matrix_types:
                    if matrix_type in matrix_changes[layer_num]:
                        if round_idx < len(matrix_changes[layer_num][matrix_type]):
                            round_changes.append(matrix_changes[layer_num][matrix_type][round_idx])
            overall_changes.append(np.mean(round_changes) if round_changes else 0)
        
        ax3.plot(rounds, overall_changes, 'ro-', linewidth=3, markersize=8)

        positive_overall = [v for v in overall_changes if v > 0]
        if setup_log_scale_axis(ax3, positive_overall, 'y'):
            ax3.set_ylabel('Average Weight Change (×1e-6) - Log Scale')
            
            for i, (r, c) in enumerate(zip(rounds, overall_changes)):
                if c > 0 and i % 2 == 0:  
                    ax3.annotate(f'{c:.1f}', (r, c), textcoords="offset points", 
                                xytext=(0,15), ha='center', fontsize=9)
        else:
            ax3.set_ylabel('Average Weight Change (×1e-6)')
            
            for r, c in zip(rounds, overall_changes):
                ax3.annotate(f'{c:.2f}', (r, c), textcoords="offset points", 
                            xytext=(0,15), ha='center', fontsize=10)
        
        ax3.set_title('Overall Average Change (All Matrices)')
        ax3.set_xlabel('Round')
        ax3.grid(True, alpha=0.3)

        ax4 = axes[1, 1]
        if matrix_changes and rounds:
            final_matrix_changes = {mt: [] for mt in matrix_types}
            
            for layer_num in matrix_changes:
                for matrix_type in matrix_types:
                    if matrix_type in matrix_changes[layer_num]:
                        if matrix_changes[layer_num][matrix_type]:
                            final_matrix_changes[matrix_type].append(
                                matrix_changes[layer_num][matrix_type][-1])

            matrix_avgs = []
            matrix_labels = []
            bar_colors = []
            for matrix_idx, matrix_type in enumerate(matrix_types):
                if final_matrix_changes[matrix_type]:
                    avg_change = np.mean(final_matrix_changes[matrix_type])
                    matrix_avgs.append(avg_change)
                    matrix_labels.append(f'{matrix_type.upper()}')
                    bar_colors.append(matrix_colors[matrix_idx])
            
            bars = ax4.bar(matrix_labels, matrix_avgs, color=bar_colors, alpha=0.7)

            positive_avgs = [v for v in matrix_avgs if v > 0]
            if setup_log_scale_axis(ax4, positive_avgs, 'y'):
                ax4.set_ylabel('Average Weight Change (×1e-6) - Log Scale')
            else:
                ax4.set_ylabel('Average Weight Change (×1e-6)')
            
            ax4.set_title(f'Final Round Matrix Type Averages (Round {rounds[-1]})')
            ax4.set_xlabel('Matrix Type')
            ax4.grid(True, alpha=0.3)

            for bar, avg in zip(bars, matrix_avgs):
                height = bar.get_height()
                if height > 0:  
                    ax4.annotate(f'{avg:.1f}', xy=(bar.get_x() + bar.get_width()/2, height),
                                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                                fontsize=10)
    
    plt.tight_layout()

    save_path = os.path.join(log_dir, f"{save_prefix}_summary.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.close()  

def print_statistics(results):
    """
    Print statistical information - modified to show individual matrix statistics
    """
    print("\n" + "="*50)
    print("LoRA Weight Change Statistics (×1e-6)")
    print("="*50)
    
    for model_name, data in results.items():
        print(f"\nModel: {model_name}")
        rounds = data['rounds']
        matrix_changes = data['matrix_changes']
        
        print(f"Analysis rounds: {rounds}")
        print(f"Number of layers: {len(matrix_changes)}")

        matrix_types = ['q', 'k', 'v', 'o']
        matrix_stats = {}
        
        for matrix_type in matrix_types:
            type_changes = []
            for layer_num in matrix_changes:
                if matrix_type in matrix_changes[layer_num]:
                    type_changes.extend(matrix_changes[layer_num][matrix_type])
            if type_changes:
                matrix_stats[matrix_type] = {
                    'mean': np.mean(type_changes),
                    'std': np.std(type_changes),
                    'max': np.max(type_changes),
                    'min': np.min(type_changes),
                    'count': len(type_changes)
                }
        
        print(f"\nMatrix type statistics (×1e-6):")
        for matrix_type, stats in matrix_stats.items():
            print(f"  {matrix_type.upper()} Matrix:")
            print(f"    Mean: {stats['mean']:.3f} (±{stats['std']:.3f})")
            print(f"    Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
            print(f"    Count: {stats['count']}")
            
            if stats['min'] > 0:
                dynamic_range = stats['max'] / stats['min']
                print(f"    Dynamic Range: {dynamic_range:.1f}x (suggests {'log scale' if dynamic_range > 10 else 'linear scale'})")

        all_changes = []
        for layer_num in matrix_changes:
            for matrix_type in matrix_changes[layer_num]:
                all_changes.extend(matrix_changes[layer_num][matrix_type])
        
        if all_changes:
            positive_changes = [c for c in all_changes if c > 0]
            print(f"\nOverall statistics (×1e-6):")
            print(f"  Mean: {np.mean(all_changes):.3f}")
            print(f"  Std: {np.std(all_changes):.3f}")
            print(f"  Max: {np.max(all_changes):.3f}")
            print(f"  Min: {np.min(all_changes):.3f}")
            print(f"  Total measurements: {len(all_changes)}")
            print(f"  Positive values: {len(positive_changes)}")
            if positive_changes:
                overall_range = np.max(positive_changes) / np.min(positive_changes)
                print(f"  Dynamic Range (positive): {overall_range:.1f}x (suggests {'log scale' if overall_range > 10 else 'linear scale'})")

def list_cached_results(log_dir):
    """
    List all available cached results
    """
    try:
        cache_files = [f for f in os.listdir(log_dir) 
                      if f.startswith('lora_analysis_cache_') and f.endswith('_summary.json')]
        
        if not cache_files:
            print("No cached results found")
            return
        
        print("\nAvailable cached results:")
        print("-" * 50)
        
        for cache_file in sorted(cache_files):
            summary_path = os.path.join(log_dir, cache_file)
            try:
                with open(summary_path, 'r') as f:
                    summary = json.load(f)
                
                cache_key = summary.get('cache_key', 'Unknown')
                creation_time = summary.get('creation_time', 'Unknown')
                models = summary.get('models', [])
                
                print(f"Cache Key: {cache_key}")
                print(f"Models: {models}")
                print(f"Creation Time: {creation_time}")
                print("-" * 30)
                
            except Exception as e:
                print(f"Error reading {cache_file}: {e}")
                
    except Exception as e:
        print(f"Error listing cached results: {e}")

def main():
    """
    Main function
    """
    log_dir = os.path.join("/home/whr/FedAdapter/idea/logs/2025_07_23_15_24_36")
    
    if not os.path.exists(log_dir):
        print(f"Error: Directory {log_dir} does not exist")
        return

    list_cached_results(log_dir)
    
    print("Starting LoRA weight change analysis (lora_B × lora_A) with individual matrix tracking and adaptive scaling...")
    results = analyze_transformer_changes(log_dir)
    
    if not results:
        print("No valid parameter files found or unable to parse filenames")
        return

    print_statistics(results)
    
    print("\nGenerating visualization charts with adaptive logarithmic scaling...")

    plot_summary_trends(results, log_dir, "lora_summary_individual")
    
    print(f"Analysis completed! All plots saved to: {log_dir}")

if __name__ == "__main__":
    main()
