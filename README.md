# Setup

## Installation

- Hardware
  - a GPU server equipped with $256$GB RAM and six NVIDIA GeForce RTX $4090$ GPUs, each with $24$GB of VRAM
    - OS: Ubuntu 20.04
    - Cuda: 12.8
    - Python: 3.10.16
    - PyTorch: 2.5.1
    - Transformers: 4.51.0
  - Nvidia Jetson AGX Orin 32G
    - OS: Jetpack 5.1.5, L4T 35.6.1
    - Cuda: 11.4
    - Python: 3.8.20
    - PyTorch: 2.1.0a0+41361538.nv23.6
    - Transformers: 4.46.3

### Server

```bash
conda env create -f eelora.yml
```

### Jetson

Python and PyTorch should be compatible with Jetpack. Refer to [this](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048) for downloading the correct versions of Python and PyTorch.

```bash
conda create --name eelora python=3.8.20
conda activate eelora
pip install ./torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
pip install numpy==1.24.4 whru pympler transformers matplotlib peft datasets pynvml rouge_score evaluate flask
```

## Config

```bash
# specify your root directory of the program
echo "export EELORA_HOME==/home/xxx/PATH" >> ~/.bashrc
echo "export LLM_HOME==/home/xxx/PATH" >> ~/.bashrc
echo "export HF_DATASETS_CACHE==/home/xxx/PATH" >> ~/.bashrc
source ~/.bashrc
# reload your terminal
# test whether the environment variable is correctly configured
echo $EELORA_HOME 
python -c "import os;print(os.environ.get('EELORA_HOME'))"
```

## Dataset

```bash
cd $EELORA_HOME/data
# specify the datasets you would like to use in this script and run it
source download_data.sh
# download the corresponding partition files
source download_partition.sh
```

## Model

We directly download pre-trained models from Hugging Face.

```bash
cd $LLM_HOME/model
# BERT-large
git lfs clone https://huggingface.co/google-bert/bert-large-uncased

# RoBERTa-large
git lfs clone https://huggingface.co/FacebookAI/roberta-large

# DistilBERT
git lfs clone https://huggingface.co/distilbert/distilbert-base-uncased

# Llama-3.2-3B
git lfs clone git@hf.co:meta-llama/Llama-3.2-3B-Instruct
```

# Experiment

Launch the profiler on Jetson first:

```bash
sudo iptables -I INPUT -p tcp --dport 20000 -j ACCEPT
cd $EELORA_HOME/idea
python client_profiler.py
```

## FedPETuning

```bash
cd $EELORA_HOME/idea
nohup python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
--gpu_id 0 --save_gpu_id 1 --eval_gpu_id 1 \
--dataset 20news --cache_dir $EELORA_HOME/cache_dir --data_file $EELORA_HOME/data/fednlp_data/data_files/20news_data.h5 --partition_file $EELORA_HOME/data/fednlp_data/partition_files/20news_partition.h5 --partition_method niid_label_clients=100_alpha=0.1 --max_seq_length 256 \
--model_type bert --model_name $LLM_HOME/model/bert-large-uncased --do_lower_case True \
--train_batch_size 4 --eval_batch_size 512 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 10 \
--use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense" --ft_start_index 0 --ft_stop_index 24 --lora_reduce_method "fedavg" \
--log_level "DEBUG" \
> 60.log 2>&1 &
```

## FFA-LoRA

```bash
cd $EELORA_HOME/idea
nohup python 4.test_distributed_train_iteration_ffalora.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
--gpu_id 0 --save_gpu_id 1 --eval_gpu_id 1 \
--dataset 20news --cache_dir $EELORA_HOME/cache_dir --data_file $EELORA_HOME/data/fednlp_data/data_files/20news_data.h5 --partition_file $EELORA_HOME/data/fednlp_data/partition_files/20news_partition.h5 --partition_method niid_label_clients=100_alpha=0.1 --max_seq_length 256 \
--model_type bert --model_name $LLM_HOME/model/bert-large-uncased --do_lower_case True \
--train_batch_size 4 --eval_batch_size 512 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 10 \
--use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense" --ft_start_index 0 --ft_stop_index 24 --lora_reduce_method "fedavg" \
--log_level "DEBUG" \
> 60.log 2>&1 &
```

## FedEXLoRA

```bash
cd $EELORA_HOME/idea
nohup python 4.test_distributed_train_iteration_fedexlora.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
--gpu_id 0 --save_gpu_id 1 --eval_gpu_id 1 \
--dataset 20news --cache_dir $EELORA_HOME/cache_dir --data_file $EELORA_HOME/data/fednlp_data/data_files/20news_data.h5 --partition_file $EELORA_HOME/data/fednlp_data/partition_files/20news_partition.h5 --partition_method niid_label_clients=100_alpha=0.1 --max_seq_length 256 \
--model_type bert --model_name $LLM_HOME/model/bert-large-uncased --do_lower_case True \
--train_batch_size 4 --eval_batch_size 512 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 10 \
--use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense" --ft_start_index 0 --ft_stop_index 24 --lora_reduce_method "fedexlora" \
--log_level "DEBUG" \
> 60.log 2>&1 &
```

## iFLoRA

```bash
cd $EELORA_HOME/idea
nohup python 4.test_distributed_train_ep_threshold.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
--gpu_id 0 --save_gpu_id 1 --eval_gpu_id 1 \
--dataset 20news --cache_dir $EELORA_HOME/cache_dir --data_file $EELORA_HOME/data/fednlp_data/data_files/20news_data.h5 --partition_file $EELORA_HOME/data/fednlp_data/partition_files/20news_partition.h5 --partition_method niid_label_clients=100_alpha=0.1 --max_seq_length 256 \
--model_type bert --model_name $LLM_HOME/model/bert-large-uncased --do_lower_case True \
--train_batch_size 4 --eval_batch_size 512 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 10 \
--use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense" --ft_start_index 0 --ft_stop_index 24 --lora_reduce_method "fedsvd" \
--adaptive_lora_rank --adaptive_lora_threshold 0.9 \
--watch_param --ep_freezing_period 50 --ep_max_len 20 --ep_threshold 0.1 --ep_warmup_period 100 --lora_ft_granularity "matrix" \
--log_level "DEBUG" \
> 60.log 2>&1 &
```

