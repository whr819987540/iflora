#!/bin/bash

# llama squad fedpetuning
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "squad2.0" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# llama samsum fedpetuning
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "samsum" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# llama squad2.0 ffalora
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration_ffalora.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "squad2.0" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# llama samsum ffalora
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration_ffalora.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "samsum" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# llama squad eelora
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "squad2.0" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 2 --lora_alpha 2 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# llama samsum eelora
for ft_start_index in {0..27}
do
    python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
    --gpu_id 0 --save_gpu_id 0 \
    --computation_time_evaluate \
    --dataset "samsum" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir \
    --model_type llama3.2 --model_root_dir /home/whr/llm/model --model_name "Llama-3.2-3B-Instruct" --do_lower_case True \
    --train_batch_size 2 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
    --use_lora --lora_rank 3 --lora_alpha 3 --lora_ft_parts "self_attn.q_proj" "self_attn.k_proj" "self_attn.v_proj" "self_attn.o_proj" --ft_start_index $ft_start_index --ft_stop_index 28 --lora_reduce_method "fedavg"
done

# for ft_start_index in {0..23}
# do
#     python 4.test_distributed_train_iteration.py --client_num 100 --client_num_per_round 10 --client_pool_cache_size 100 --comm_round 50000 \
#     --gpu_id 0 --save_gpu_id 0 \
#     --computation_time_evaluate \
#     --dataset "20news" --dataset_root_dir /home/whr/hust_2/llm/dataset --cache_dir $EELORA_HOME/cache_dir --data_file $EELORA_HOME/data/fednlp_data/data_files/20news_data.h5 --partition_file $EELORA_HOME/data/fednlp_data/partition_files/20news_partition.h5 --partition_method niid_label_clients=100_alpha=0.1 --max_seq_length 256 \
#     --model_type bert --model_root_dir /home/whr/hust_2/llm/model --model_name "bert-large-uncased" --do_lower_case True \
#     --train_batch_size 4 --eval_batch_size 16 --optimizer "sgd" --lr 1e-2 --min_lr 1e-2 --local_steps 5 --test_interval 2 \
#     --use_lora --lora_rank 32 --lora_alpha 32 --lora_ft_parts "attention.self.query" "attention.self.key" "attention.self.value" "attention.output.dense" --ft_start_index $ft_start_index --ft_stop_index 24 --lora_reduce_method "fedavg"
# done
