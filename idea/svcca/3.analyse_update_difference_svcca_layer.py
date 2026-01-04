import sys
import os
EELORA_HOME = os.environ.get("EELORA_HOME")
if EELORA_HOME is None:
    raise ValueError
sys.path.append(EELORA_HOME)
print(sys.path)
import os, re, glob, argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from sklearn.utils.extmath import randomized_svd
from sklearn.cross_decomposition import CCA
import matplotlib.pyplot as plt
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed
plt.style.use('seaborn-v0_8-darkgrid')

dtype = torch.float16
SVD_VAR_KEEP = .9     
ROUNDS = 10
SVD_VAR_KEEP = .99     
ROUNDS = 86
SVD_VAR_KEEP = .99     
ROUNDS = 51
SVD_VAR_KEEP = .99     
ROUNDS = 11

ROUND_PAT = re.compile(r".*_(\d+)\.pt$")
base_model = None

def list_checkpoints(ckpt_dir):
    files = glob.glob(os.path.join(ckpt_dir, "*.pt"))
    ckpts = []
    for fp in files:
        m = ROUND_PAT.match(fp)
        if m:
            ckpts.append((int(m.group(1)), fp))
    ckpts.sort(key=lambda x: x[0])   
    return ckpts                     

def load_lora(base_model_name: str, lora_pt_path: str, device: str = "cuda"):
    global base_model
    if base_model is None:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
        )
    model = deepcopy(base_model)
    
    model.to(device)
    
    sd_lora = torch.load(lora_pt_path, map_location=device)

    pairs = {}   
    for k, v in sd_lora.items():
        if ".lora_A" in k:
            base_key = k.replace(".lora_A.default.weight", ".weight")                        .replace(".lora_A.weight", ".weight")                        .replace("base_model.model.", "")
            pairs.setdefault(base_key, {})["A"] = v.to(dtype=dtype)
        elif ".lora_B" in k:
            base_key = k.replace(".lora_B.default.weight", ".weight")                        .replace(".lora_B.weight", ".weight")                        .replace("base_model.model.", "")
            pairs.setdefault(base_key, {})["B"] = v.to(dtype=dtype)

    missing = []
    for base_key, mats in pairs.items():
        A, B = mats.get("A"), mats.get("B")
        if A is None or B is None:
            print(f"⚠️  缺少成对的 A/B：{base_key}")
            continue

        delta_w = B @ A               
        try:
            param = dict(model.named_parameters())[base_key]
        except KeyError:
            missing.append(base_key)
            continue

        param.data = param.data + delta_w

    if missing:
        print("⚠️  找不到以下权重，无法注入 LoRA：", missing)

    model.eval()
    return model

def build_dataloader(tokenizer):
    dataset_root_dir = "/home/whr/hust_2/llm/dataset"
    model_name = "Llama-3.2-3B-Instruct"
    dataset_path = os.path.join(dataset_root_dir, "SQuAD2.0")
    dataset = "squad2.0"
    train_batch_size = 1
    manual_seed = 42
    eval_batch_size = 16
    
    from base import get_preprocess_function
    from datasets import Dataset
    from copy import deepcopy

    preprocess_function = get_preprocess_function(model_name, dataset, False)
    raw_path = os.path.join(dataset_path, "train_no_empty_answer.json")
    preprocessed_path = os.path.join(dataset_path, f"train_no_empty_answer_preprocessed_{model_name}_BS={train_batch_size}_central.json")
    if os.path.exists(preprocessed_path):
        train_dataset = Dataset.from_json(preprocessed_path)
    else:

        train_dataset = Dataset.from_json(raw_path)
        train_dataset = train_dataset.shuffle(seed=manual_seed)

        train_dataset = train_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=train_batch_size,
            remove_columns=["id", "title", "context", "question", "answers"],
            fn_kwargs={"tokenizer":tokenizer},
        )
        train_dataset.to_json(preprocessed_path)
    
    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    train_dataloader = DataLoader(train_dataset, shuffle=False, batch_size=train_batch_size, drop_last=True)
    print(f"len(train_dataloader): {len(train_dataloader)}")
    
    preprocess_function = get_preprocess_function(model_name, dataset, True)
    raw_path = os.path.join(dataset_path, "validation_no_empty_answer.json")
    preprocessed_path = os.path.join(dataset_path, f"validation_no_empty_answer_preprocessed_{model_name}_central.json")
    
    if os.path.exists(preprocessed_path):
        test_dataset = Dataset.from_json(preprocessed_path)
    else:

        test_dataset = Dataset.from_json(raw_path)
        print("preprocess dataset")
        test_dataset = test_dataset.map(
            preprocess_function,
            batched=True,
            batch_size=eval_batch_size,
            remove_columns=["id", "title", "context", "question"],
            fn_kwargs={"tokenizer":tokenizer},
        )

        test_dataset.to_json(preprocessed_path)
    print("convert to tensor")
    tmp_test_dataset = deepcopy(test_dataset).remove_columns(["answers"])
    tmp_test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    from torch.utils.data import Subset
    tmp_test_dataset = Subset(tmp_test_dataset, range(64))
    test_dataloader = DataLoader(tmp_test_dataset, shuffle=False, batch_size=eval_batch_size)
    print(f"test_sample_number={len(tmp_test_dataset)}, bs={eval_batch_size}, len(test_dataloader)={len(test_dataloader)}")
    print("convert is done")

    return test_dataloader

def collect_layer_activations(model, dataloader, device):
    acts_gpu, handles = [], []

    def mk_hook(layer_idx):
        def hook(_, __, output):
            
            if isinstance(output, tuple):
                hidden = output[0]
            elif hasattr(output, "hidden_states"):
                hidden = output.hidden_states
            else:
                hidden = output  

            h = hidden.to(torch.float32)                              
            h = h.permute(2, 0, 1).reshape(h.size(-1), -1)            
            acts_gpu[layer_idx].append(h)
        return hook

    for idx, blk in enumerate(model.model.layers):
        acts_gpu.append([])                                            
        handles.append(blk.register_forward_hook(mk_hook(idx)))

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _ = model(**batch)

    layer_outputs = [torch.cat(buf, dim=1).to(device) for buf in acts_gpu]  

    for h in handles:
        h.remove()

    return layer_outputs

def _inv_sqrt(mat: torch.Tensor, eps: float = 1e-6):
    
    eigval, eigvec = torch.linalg.eigh(mat)            
    eigval_clamped = torch.clamp(eigval, min=eps)      
    inv_sqrt = eigvec @ torch.diag(torch.rsqrt(eigval_clamped)) @ eigvec.T
    return inv_sqrt

def svcca_torch(
    X: torch.Tensor,       
    Y: torch.Tensor,       
    var_keep: float = 0.99,
    eps: float = 1e-6,
    device: str | torch.device = "cuda",
):
    X = X.to(device, dtype=torch.float32)
    Y = Y.to(device, dtype=torch.float32)

    X = X - X.mean(dim=1, keepdim=True)
    Y = Y - Y.mean(dim=1, keepdim=True)

    def reduce(M):
        
        U, S, _ = torch.linalg.svd(M, full_matrices=False)
        var_cum = torch.cumsum(S**2, dim=0) / torch.sum(S**2)
        k = int((var_cum < var_keep).sum()) + 1        
        return (U[:, :k].T @ M)                        

    Xr = reduce(X)
    Yr = reduce(Y)
    k  = min(Xr.shape[0], Yr.shape[0])

    Xr, Yr = Xr[:k], Yr[:k]                            
    N      = Xr.shape[1]

    C_xx = (Xr @ Xr.T) / (N - 1) + eps * torch.eye(k, device=device)
    C_yy = (Yr @ Yr.T) / (N - 1) + eps * torch.eye(k, device=device)
    C_xy =  (Xr @ Yr.T) / (N - 1)

    C_xx_m12 = _inv_sqrt(C_xx, eps)
    C_yy_m12 = _inv_sqrt(C_yy, eps)

    T   = C_xx_m12 @ C_xy @ C_yy_m12                   
    _, S, _ = torch.linalg.svd(T)                      

    return S.mean().item()                             

def svcca(X, Y, var_keep=SVD_VAR_KEEP):
    def reduce(mat):
        U, S, _ = randomized_svd(mat, n_components=min(mat.shape)-1)
        cum = np.cumsum(S**2) / np.sum(S**2)
        k = np.searchsorted(cum, var_keep) + 1
        return (U[:, :k].T @ mat)                    

    Xr, Yr = reduce(X), reduce(Y)
    k = min(Xr.shape[0], Yr.shape[0])

    cca = CCA(n_components=k, max_iter=1000)
    Xc, Yc = cca.fit_transform(Xr.T, Yr.T)           
    corrs = np.corrcoef(Xc.T, Yc.T).diagonal(offset=k)
    return corrs.mean()

def svcca_job(layer_idx, acts_r_layer, acts_final_layer, device):
    torch.cuda.set_device(device)                
    score = svcca_torch(
        acts_r_layer.to(device, non_blocking=True),
        acts_final_layer.to(device, non_blocking=True),
        var_keep=SVD_VAR_KEEP,
        device=device
    )
    return layer_idx, score

def main(args):
    ckpts = list_checkpoints(args.ckpt_dir)
    assert len(ckpts) >= 2, "至少需要两个 round 才能比较!"
    
    ckpts = ckpts[:ROUNDS]

    final_step, final_path = ckpts[-1]
    print(f"以 round={final_step} 作为基准。共 {len(ckpts)} 个 checkpoint")

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, use_fast=False
    )
    tokenizer.pad_token = '<|finetune_right_pad_id|>'
    tokenizer.padding_side = 'left'
    dl = build_dataloader(tokenizer)

    model_final = load_lora(args.base_model, final_path, args.device)
    acts_final = collect_layer_activations(model_final, dl, args.device)
    del model_final
    torch.cuda.empty_cache()
    
    n_layers   = len(acts_final)
    print(f"模型共有 {n_layers} 层 Transformer")

    svcca_mat = np.zeros((n_layers, len(ckpts)))   

    for col, (step, ckpt_path) in enumerate(ckpts):
        print(f"[{col+1}/{len(ckpts)}] round={step}")
        if step == final_step:
            svcca_mat[:, col] = 1.0
            continue

        model_r = load_lora(args.base_model, ckpt_path, args.device)
        acts_r  = collect_layer_activations(model_r, dl, args.device)

        del model_r
        torch.cuda.empty_cache()

        svcca_devices = [0, 1, 2, 3]
        n_gpus = len(svcca_devices)
        futures = []
        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            
            for l in range(n_layers):
                dev = svcca_devices[l % n_gpus]
                futures.append(
                    pool.submit(svcca_job, l, acts_r[l], acts_final[l], dev)
                )

            for f in as_completed(futures):
                l, score = f.result()
                svcca_mat[l, col] = score
                print(f"\tLayer {l:<2d} finished on {svcca_mat[l, col]:.4f}")

        torch.cuda.empty_cache()

    rounds = [s for s, _ in ckpts]
    plt.figure(figsize=(10, 5))
    for l in range(n_layers):
        plt.plot(rounds, svcca_mat[l], label=f"layer {l}")
    plt.xlabel("Round / Step")
    plt.ylabel("SVCCA similarity to final round")
    plt.title("Layer-wise SVCCA vs. Training Round")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    path = os.path.dirname(os.path.abspath(__file__))
    pic_path = os.path.join(path, f"svcca-rounds={ROUNDS}_threshold={SVD_VAR_KEEP}.png")
    plt.savefig(pic_path)
    print(f"图已保存到 {pic_path}")

    pkl_path  = os.path.join(path, f"svcca-rounds={ROUNDS}_threshold={SVD_VAR_KEEP}.pkl")
    import pickle
    with open(pkl_path, "wb") as f:
        pickle.dump(
            {"svcca": svcca_mat,             
            "var_keep": SVD_VAR_KEEP,
            "layers": svcca_mat.shape[0],
            "rounds": svcca_mat.shape[1]},
            f,
            protocol=pickle.HIGHEST_PROTOCOL     
        )
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", required=True,
                        help="LoRA checkpoint 所在目录")
    parser.add_argument("--base_model", default="meta-llama/Meta-Llama-3-3B-Instruct",
                        help="基座模型")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default="svcca_rounds.png")
    args = parser.parse_args()
    main(args)
    
    """
python 3.analyse_update_difference_svcca_layer.py \
--ckpt_dir /home/whr/FedAdapter/idea/logs/2025_07_23_15_24_36 \
--base_model /home/whr/llm/model/Llama-3.2-3B-Instruct \
--device cuda:3
    """
