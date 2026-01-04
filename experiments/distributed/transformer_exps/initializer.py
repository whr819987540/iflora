import random

import numpy as np
import torch
from transformers import (
    BertConfig,
    BertTokenizer,
    BertForTokenClassification,
    BertForQuestionAnswering,
    DistilBertConfig,
    DistilBertTokenizer,
    DistilBertForQuestionAnswering,
    BartConfig, 
    BartForConditionalGeneration, 
    BartTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
    RobertaTokenizer
)
import logging

from model.transformer.bert_model import BertForSequenceClassification

from transformers import AutoModel, AutoModelForSequenceClassification

from transformers import DistilBertForSequenceClassification

def create_model_o(args, formulation="classification", adapter:bool=True):
    
    MODEL_CLASSES = {
        "classification": {
            "bert": (BertConfig, AutoModelForSequenceClassification, BertTokenizer),
            
            "distilbert": (DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizer), 

            "roberta": (RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer),
            
        },
        "seq_tagging": {

        },
        "span_extraction": {
            "bert": (BertConfig, BertForQuestionAnswering, BertTokenizer),
            "distilbert": (DistilBertConfig, DistilBertForQuestionAnswering, DistilBertTokenizer),
        },
        "seq2seq": {
            "bart": (BartConfig, BartForConditionalGeneration, BartTokenizer),
            
        }
    }
    
    config_class, model_class, tokenizer_class = MODEL_CLASSES[formulation][
        args.model_type]
    import os

    inherit = True 
    if args.evaluate_during_training_steps == 300: 
        inherit = False
    
    if args.evaluate_during_training_steps == 200: 
        inherit = True

    if os.path.exists(os.path.join(args.output_dir, "pytorch_model.bin")) and inherit == True:
        logging.info("There is trained models(adapters), loaded!")
        config = config_class.from_pretrained(args.output_dir)
        model = model_class.from_pretrained(args.output_dir)
        if adapter:
            adapter_list = []
            for i in range(int(64/8)):
                adapter_list.append(str(i))
            
            model.train_adapter(adapter_list)
        if formulation != "seq2seq":
            tokenizer = tokenizer_class.from_pretrained(
                args.model_name, do_lower_case=args.do_lower_case, local_files_only=True)
        else:
            tokenizer = [None, None]
            tokenizer[0] = tokenizer_class.from_pretrained(args.model_name, local_files_only=True)
            tokenizer[1]= tokenizer[0]
    else:
        model_path = os.path.join(args.model_root_dir, args.model_name)
        config = config_class.from_pretrained(model_path, **args.config)
        model = model_class.from_pretrained(model_path, config=config)
        width = 64
        u_adapter_size = 8 
        rf = int(768 / u_adapter_size)

        adapter_num = int(width / u_adapter_size)
        
        adapter_config = {'original_ln_before':True, 'original_ln_after':True, 'residual_before_ln':True, 'adapter_residual_before_ln':False, 'ln_before':False, 'ln_after':False, 'mh_adapter':False, 'output_adapter':True, 'non_linearity':'relu', 'reduction_factor':rf, 'inv_adapter':None, 'inv_adapter_reduction_factor':None, 'cross_adapter':False, 'leave_out':[]} 
        if args.dataset == "20news":
            num_labels = 20
        if args.dataset == "onto":
            num_labels = 37
        if args.dataset == "agnews":
            num_labels = 4
        if args.dataset == "semeval_2010_task8":
            num_labels = 19
        adapter_list = []
        if adapter:
            for i in range(adapter_num):
                model.add_adapter(str(i),config=adapter_config)
                adapter_list.append(str(i)) 

        if adapter:
            
            model.train_adapter(adapter_list)
        if formulation != "seq2seq":
            tokenizer = tokenizer_class.from_pretrained(
                model_path, do_lower_case=args.do_lower_case, local_files_only=True)
        else:
            tokenizer = [None, None]
            tokenizer[0] = tokenizer_class.from_pretrained(model_path)
            tokenizer[1]= tokenizer[0]

    return config, model, tokenizer

def create_model(args, formulation="classification"):
    
    MODEL_CLASSES = {
        "classification": {
            "bert": (BertConfig, BertForSequenceClassification , BertTokenizer),
            "distilbert": (DistilBertConfig, AutoModelWithHeads, DistilBertTokenizer), 

        },
        "seq_tagging": {
            "bert": (BertConfig, BertForTokenClassification, BertTokenizer),
            "distilbert": (DistilBertConfig, AutoModelWithHeads, DistilBertTokenizer),
            
        },
        "span_extraction": {
            "bert": (BertConfig, BertForQuestionAnswering, BertTokenizer),
            "distilbert": (DistilBertConfig, DistilBertForQuestionAnswering, DistilBertTokenizer),
        },
        "seq2seq": {
            "bart": (BartConfig, BartForConditionalGeneration, BartTokenizer),
            
        }
    }
    config_class, model_class, tokenizer_class = MODEL_CLASSES[formulation][
        args.model_type]

    inherit = False

    import os
    if os.path.exists(os.path.join(args.output_dir, "pytorch_model.bin")) and inherit == True:
        logging.info("There is trained models(adapters), loaded!")
        config = config_class.from_pretrained(args.output_dir)
        model = model_class.from_pretrained(args.output_dir)
        adapter_list = []
        for i in range(int(64/8)):
            adapter_list.append(str(i))
        model.set_active_adapters(adapter_list)
        model.train_adapter(adapter_list)
        if formulation != "seq2seq":
            tokenizer = tokenizer_class.from_pretrained(
                args.model_name, do_lower_case=args.do_lower_case, local_files_only=True)
        else:
            tokenizer = [None, None]
            tokenizer[0] = tokenizer_class.from_pretrained(args.model_name, local_files_only=True)
            tokenizer[1]= tokenizer[0]
    else:
        config = config_class.from_pretrained(args.model_name, **args.config)
        model = model_class.from_pretrained(args.model_name, config=config)
        width = 64
        u_adapter_size = 8 
        rf = int(768 / u_adapter_size)

        adapter_num = int(width / u_adapter_size)

        adapter_config = {'original_ln_before':True, 'original_ln_after':True, 'residual_before_ln':True, 'adapter_residual_before_ln':False, 'ln_before':False, 'ln_after':False, 'mh_adapter':False, 'output_adapter':True, 'non_linearity':'relu', 'reduction_factor':rf, 'inv_adapter':None, 'inv_adapter_reduction_factor':None, 'cross_adapter':False, 'leave_out':[]} 

        adapter_list = []
        for i in range(adapter_num):
            model.add_adapter(str(i),config=adapter_config)
            adapter_list.append(str(i))

        model.train_adapter(adapter_list)
        if formulation != "seq2seq":
            tokenizer = tokenizer_class.from_pretrained(
                args.model_name, do_lower_case=args.do_lower_case, local_files_only=True)
        else:
            tokenizer = [None, None]
            tokenizer[0] = tokenizer_class.from_pretrained(args.model_name)
            tokenizer[1]= tokenizer[0]

    logging.info(model)
    return config, model, tokenizer

def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def add_federated_args(parser):
    """
    parser : argparse.ArgumentParser
    return a parser added with args required by fit
    """
    
    parser.add_argument("--run_id", type=int, default=0)

    parser.add_argument("--is_debug_mode", default=0, type=int,
                        help="is_debug_mode")

    parser.add_argument('--dataset', type=str, default='agnews', metavar='N',
                        help='dataset used for training')
    parser.add_argument('--dataset_root_dir', type=str, default='/home/usr/llm/dataset', metavar='N',
                        help='root directory of the datasets')

    parser.add_argument(
        '--data_file_path', type=str,
        default='/home/bill/fednlp_data/data_files/agnews_data.h5',
        help='data h5 file path')

    parser.add_argument(
        '--partition_file_path', type=str,
        default='/home/bill/fednlp_data/partition_files/agnews_partition.h5',
        help='partition h5 file path')

    parser.add_argument('--partition_method', type=str, default='uniform',
                        help='partition method')

    parser.add_argument('--model_type', type=str, default='bert', metavar='N',
                        help='transformer model type')
    parser.add_argument('--model_name', type=str, default='bert-base-uncased', metavar='N',
                        help='transformer model name')
    parser.add_argument('--model_root_dir', type=str, default='/home/user/llm/model', metavar='N',
                        help='root directory of the models')
    parser.add_argument('--do_lower_case', type=bool, default=True, metavar='N',
                        help='transformer model name')

    parser.add_argument('--train_batch_size', type=int, default=8, metavar='N',
                        help='input batch size for training (default: 8)')
    parser.add_argument('--eval_batch_size', type=int, default=8, metavar='N',
                        help='input batch size for evaluation (default: 8)')
    parser.add_argument(
        "--eval_dataset_size", type=int,
        default=0,
    )
    parser.add_argument(
        "--eval_do_sample", action="store_true",
        default=False,
    )
    parser.add_argument(
        "--eval_num_return_sequences", type=int,
        default=1,
    )
    parser.add_argument(
        "--eval_num_beams", type=int,
        default=1,
    )
    parser.add_argument('--max_seq_length', type=int, default=128, metavar='N',
                        help='maximum sequence length (default: 128)')

    parser.add_argument('--n_gpu', type=int, default=1, metavar='EP',
                        help='how many gpus will be used ')

    parser.add_argument('--fp16', default=False, action="store_true",
                        help='if enable fp16 for training')
    parser.add_argument('--manual_seed', type=int, default=42, metavar='N',
                        help='random seed')

    parser.add_argument('--output_dir', type=str, default="/tmp/", metavar='N',
                        help='path to save the trained results and ckpts')

    parser.add_argument('--fl_algorithm', type=str, default="FedAvg",
                        help='Algorithm list: FedAvg; FedOPT; FedProx ')

    parser.add_argument('--backend', type=str, default="MPI",
                        help='Backend for Server and Client')

    parser.add_argument('--comm_round', type=int, default=10,
                        help='how many round of communications we shoud use')

    parser.add_argument('--is_mobile', type=int, default=1,
                        help='whether the program is running on the FedML-Mobile server side')

    parser.add_argument('--client_num_in_total', type=int, default=-1, metavar='NN',
                        help='number of clients in a distributed cluster')

    parser.add_argument('--client_num_per_round', type=int,
                        default=4, metavar='NN', help='number of workers')
    parser.add_argument('--client_num', type=int,
                        default=0, help='number of total clients')

    parser.add_argument('--epochs', type=int, default=-1, metavar='EP',
                        help='how many epochs will be trained locally')
    
    parser.add_argument('--local_steps', type=int, default=-1,
                        help='how many local mini-batches will be trained locally')
    parser.add_argument('--accumulate_steps', type=int, default=1,
                        help='gradient accumulation. indeed batch size is accumulate_steps * train_batch_size')

    parser.add_argument('--gradient_accumulation_steps', type=int, default=1, metavar='EP',
                        help='how many steps for accumulate the loss.')

    parser.add_argument('--client_optimizer', type=str, default='adam',
                        help='Optimizer used on the client. This field can be the name of any subclass of the torch Opimizer class.')

    parser.add_argument('--lr', type=float, default=0.1, metavar='LR',
                        help='learning rate on the client (default: 0.001)')
    parser.add_argument('--min_lr', type=float, default=1e-4,
                        help='minimum learning rate on the client (default: 0.0001)')
    parser.add_argument('--T_max', type=int, default=200)
    
    parser.add_argument('--weight_decay', type=float, default=0, metavar='N',
                        help='L2 penalty')

    parser.add_argument('--server_optimizer', type=str, default='sgd',
                        help='Optimizer used on the server. This field can be the name of any subclass of the torch Opimizer class.')

    parser.add_argument('--server_lr', type=float, default=0.1,
                        help='server learning rate (default: 0.001)')

    parser.add_argument('--server_momentum', type=float, default=0,
                        help='server momentum (default: 0)')

    parser.add_argument('--fedprox_mu', type=float, default=1,
                        help='server momentum (default: 1)')
    parser.add_argument(
        '--evaluate_during_training_steps', type=int, default=100, metavar='EP',
        help='the frequency of the evaluation during training')

    parser.add_argument('--frequency_of_the_test', type=int, default=1,
                        help='the frequency of the algorithms')

    parser.add_argument('--gpu_mapping_file', type=str, default="gpu_mapping.yaml",
                        help='the gpu utilization file for servers and clients. If there is no \
                    gpu_util_file, gpu will not be used.')

    parser.add_argument('--gpu_mapping_key', type=str,
                        default="mapping_default",
                        help='the key in gpu utilization file')

    parser.add_argument(
        '--gpu_id', type=int,
        default=0, help='gpu id for fine-tuning'
    )
    parser.add_argument(
        '--save_gpu_id', type=int,
        default=0, help='gpu id for saving client lora params'
    )
    parser.add_argument(
        '--eval_gpu_id', type=int,
        default=0, help='gpu id for evaluation'
    )
    parser.add_argument(
        "--eval_multi_gpu", action="store_true",
        default=False,
        help="If true, the eval_gpu_list argument is valid."
    )
    parser.add_argument(
        "--eval_gpu_list", nargs='+', 
        default=["1"],
    )
    parser.add_argument(
        "--svd_gpu_list", nargs='+', 
        default=[],
    )
    parser.add_argument('--ci', type=int, default=0,
                        help='CI')

    parser.add_argument('--reprocess_input_data',  action='store_true',
                        help='whether generate features')

    parser.add_argument('--freeze_layers', type=str, default='', metavar='N',
                        help='freeze which layers')

    parser.add_argument('--depth', type=int, default=0,
                        help='start-up depth')

    parser.add_argument('--width', type=int, default=8,
                        help='start-up width (adapter size)')
    
    parser.add_argument('--freq', type=int, default=60,
                        help='trial frequency (s)')

    parser.add_argument('--type', type=str, default='shallow', metavar='N',
                        help='the dirction of trial.')

    parser.add_argument(
        '--use_lora',  
        action='store_true',
        help='whether to use lora for fine tuning'
    )
    parser.add_argument(
        '--lora_rank',  
        type=int,
        default=8,
        help='rank of lora'
    )
    parser.add_argument(
        '--lora_alpha',  
        type=int,
        default=8,
        help='alpha of lora'
    )
    parser.add_argument(
        '--lora_reduce_method',  
        type=str,
        default="fedavg",
        help='fedavg, fedsvd, fedaboptim'
    )
    parser.add_argument(
        '--adaptive_lora_rank',  
        action='store_true',
        help='adapt lora rank'
    )
    parser.add_argument(
        '--adaptive_lora_threshold',
        type=float,
        default=0.9,
        help="select # singular values"
    )
    parser.add_argument(
        '--increasing_lora_rank',  
        action='store_true',
        help='increasing lora rank'
    )

    parser.add_argument(
        '--ft_increasing_depth',  
        action='store_true',
        help="increase fine-tuned layers' depth"
    )
    parser.add_argument(
        '--ft_start_index',  
        type=int,
        default=0,
        help='index starts from the transformer near input layer'
    )
    parser.add_argument(
        '--ft_stop_index',  
        type=int,
        default=12,
    )
    parser.add_argument(
        '--lora_ft_parts', 
        nargs='+', 
        default=["attention.self.query", "attention.self.value"],
        help='parts of a layer for fine-tuning',
    )
    parser.add_argument(
        '--lora_ft_granularity', 
        type=str, 
        default="layer",
        help='freezing at layer or matrix'
    )

    parser.add_argument(
        '--test_interval',  
        type=int,
        default=10,
        help='test interval'
    )

    parser.add_argument(
        '--log_level',
        type=str,
        default='INFO',
        help="log level"
    )
    parser.add_argument(
        '--log_root_dir',
        type=str,
        default=''
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        default='sgd',
        help="sgd, adam"
    )
    parser.add_argument(
        '--momentum',
        type=float,
        default=0.5,
        help="momentum"
    )
    parser.add_argument(
        '--cache_dir',
        type=str,
        default="./cache_dir"
    )
    parser.add_argument(
        '--client_pool_cache_size',
        type=int,
        default=100,
    )
    parser.add_argument(
        '--bandwidth',
        type=float,
        default=2.0,
        help="clients' bandwidth (MB)"
    )
    parser.add_argument(
        '--reconfig_interval',
        type=float,
        default=10000,
        help="reconfig the LoRA hyperparameters in # seconds"
    )

    parser.add_argument(
        '--watch_param',
        action='store_true',
        help="watch the change rate of model params"
    )
    parser.add_argument(
        '--watcher_save_device',
        type=int,
        default=1,
        help="the device that watcher saves the model"
    )

    parser.add_argument(
        '--reconfig_patience',
        type=int,
        default=30,
        help="config for ReconfigOnPlateau: in # round, the metric should be checked"
    )
    parser.add_argument(
        '--reconfig_factor',
        type=float,
        default=0.05,
        help="config for ReconfigOnPlateau: reconfig if the metric increases less than #%"
    )
    parser.add_argument(
        '--reconfig_cooldown',
        type=int,
        default=0,
        help="config for ReconfigOnPlateau: it won't be reconfiged in # rounds if it's reconfiged. At the beginning of training, it won't be configured in the first # rounds."
    )

    parser.add_argument(
        '--selective_aggregation',  
        action='store_true',
        help='whether to use lora for fine tuning'
    )
    
    parser.add_argument(
        '--computation_time_evaluate',  
        action='store_true',
        help='evaluate computation',
        default=False,
    )

    parser.add_argument(
        '--data_shift',  
        action='store_true',
        help='data shift',
        default=False,
    )
    parser.add_argument(
        '--data_shift_round',
        type=int,
        default=1000,
        help='max queue length for ep',
    )
    
    parser.add_argument(
        '--ep_max_len',
        type=int,
        default=20,
        help='max queue length for ep',
    )
    parser.add_argument(
        '--ep_threshold',
        type=float,
        default=0.1,
        help='threshold for sum_L2, L2_sum or ep',
    )
    parser.add_argument(
        '--ep_freeze_window',
        type=int,
        default=30
    )
    parser.add_argument(
        '--ep_unfreeze_window',
        type=int,
        default=30
    )
    parser.add_argument(
        '--ep_warmup_period',
        type=int,
        default=10
    )
    parser.add_argument(
        '--ep_freezing_period',
        type=int,
        default=5
    )

    return parser

def check_args(args):
    if args.epochs <= 0 and args.local_steps <= 0:
        raise ValueError
    if args.epochs > 0 and args.local_steps > 0:
        raise ValueError
    if args.log_root_dir == "":
        import os
        args.log_root_dir = os.path.join(
            os.environ.get("EELORA_HOME"),
            "idea/logs"
        )
