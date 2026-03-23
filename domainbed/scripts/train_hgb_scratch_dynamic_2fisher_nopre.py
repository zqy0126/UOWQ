# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import argparse
import collections
import json
import os
import random
import sys
import time
import uuid

import numpy as np
import PIL
import torch
import torchvision
import torch.utils.data
from torch.utils.data import DataLoader

from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed.lib import misc
from domainbed.lib.misc import tensor_to_list
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader
from tqdm import tqdm
import logging 
import csv
import pandas as pd

logger = logging.getLogger()
time_start = time.time()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    # 原图像路径
    parser.add_argument('--data_dir', type=str)
    # 数据集的名称、类别
    parser.add_argument('--dataset', type=str, default="RotatedMNIST")
    # 测试什么算法（模块）
    parser.add_argument('--algorithm', type=str, default="ERM")
    # 任务类型，一定从三个中选择
    # parser.add_argument('--task', type=str, default="domain_generalization",
    #     choices=["domain_generalization", "domain_adaptation"])
    
    parser.add_argument('--hparams', type=str,
        help='JSON-serialized hparams dict')
    parser.add_argument('--hparams_seed', type=int, default=0,
        help='Seed for random hparams (0 means "default hparams")')
    parser.add_argument('--trial_seed', type=int, default=0,
        help='Trial number (used for seeding split_dataset and '
        'random_hparams).')
    # 确定总的随机数种子
    parser.add_argument('--seed', type=int, default=0,
        help='Seed for everything else')
    # parser.add_argument('--percheck_steps', type=int, default=None,
    #     help='Number of steps. Default is dataset-dependent.')
    parser.add_argument('--full_epoch', type=int)
    
    # 是次序，包含0！！！
    parser.add_argument('--test_envs', type=int, nargs='+', default=[0])
    # 输出路径
    parser.add_argument('--output_dir', type=str, default="train_output")
    # 值越大out数据越多
    parser.add_argument('--holdout_fraction', type=float, default=0.2)
    # # 值越大uda数据越多
    # parser.add_argument('--uda_holdout_fraction', type=float, default=0,
    #     help="For domain adaptation, % of test to use unlabeled for training.")
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--save_model_every_checkpoint', action='store_true')

    parser.add_argument('--coding_dirname', type=str, default="domainbed")
    parser.add_argument('--result_name', type=str, default="result")
    parser.add_argument('--target_perclass_list', type=str)
    parser.add_argument('--src_perclass', type=int)
    parser.add_argument('--dataset_type', type=str, default=-1)
    parser.add_argument('--presrc_path',type=str)

    parser.add_argument('--nworkers', type=int)

    args = parser.parse_args()
    args.target_perclass_list = json.loads(args.target_perclass_list)
    src_envs = [i for i in range(6) if i != args.test_envs[0]]
    # import pdb; pdb.set_trace()
    if args.hparams_seed == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    else:
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
            misc.seed_hash(args.hparams_seed, args.trial_seed))
    if args.hparams:
        # hparams.update(json.loads(args.hparams))
        try:
            with open(args.hparams, 'r') as f:
                file_hparams = json.load(f)
                hparams.update(file_hparams)
        except Exception as e:
            print(f"Error loading JSON file: {e}")
            exit(1)

    logger.info('HParams:')
    for k, v in sorted(hparams.items()):
        logger.info(f'\t{k}: {v}')

    current_file_path = os.path.abspath(__file__)
    logger.info(f"Current file path: {current_file_path}")
    log_dir = f"{args.coding_dirname}/pretrained_log/trainbc{hparams['batch_size']}_{os.path.basename(current_file_path).split('.')[0]}"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # 配置日志记录
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 设置日志格式
        handlers=[
            logging.FileHandler(f"{log_dir}/tarenv{args.test_envs[0]}_uptoep{args.full_epoch}_{args.result_name}.log"),  # 将日志写入文件
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tPyTorch: {}".format(torch.__version__))
    print("\tTorchvision: {}".format(torchvision.__version__))
    print("\tCUDA: {}".format(torch.version.cuda))
    print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    print("\tNumPy: {}".format(np.__version__))
    print("\tPIL: {}".format(PIL.__version__))

    logger.info('Args:')
    for k, v in sorted(vars(args).items()):
        logger.info(f'\t{k}: {v}')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    # import pdb; pdb.set_trace()
    save_directory=f"{args.coding_dirname}/{os.path.basename(current_file_path).split('.')[0]}/tarenv{args.test_envs[0]}_trainbc{hparams['batch_size']}_uptoep{args.full_epoch}_sd{args.seed}"
    for tar_pcls in args.target_perclass_list:
        sub_save_directory = f"{save_directory}/target_perclass_{tar_pcls}"
        os.makedirs(sub_save_directory, exist_ok=True)
        csv_writing_path = f'{sub_save_directory}/{args.result_name}_computem.csv'
        if misc.check_done_marker(csv_writing_path):
            logger.info(f"Them model{args} and target_perclass_{tar_pcls} has been trained, please change the seed value")
            continue
        else:
            with open(csv_writing_path, mode='w', newline='') as file:
                # 清空
                pass

            logger.info(f"Start to parse arguments:{args}")
            # for tar_perclass in args.target_perclass_list:
            tar_dataset = vars(datasets)[args.dataset](args.data_dir,
                args.test_envs[0], hparams, None, tar_pcls, logger, args, None, None, is_src=False)
            in_splits_num = len(tar_dataset.train_datasets[0])
            final_train_all_samples_num = tar_dataset.final_train_all_samples_num
            train_loaders_list_tar, eval_loaders_list_tar = misc.only_get_loaders(tar_dataset, hparams, args)
            train_loaders_list = train_loaders_list_tar
            eval_loaders_list = eval_loaders_list_tar

            logger.info(f"Env tar {args.test_envs[0]} has {in_splits_num} samples")
            logger.info(f"Env tar {args.test_envs[0]} has {len(train_loaders_list[0])} batches")
            logger.info(f"Env tar {args.test_envs[0]} has {len(eval_loaders_list[0])} eval batches")
            eval_loader_names = [f'tar_real_env{args.test_envs[0]}_in']
        
            algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            all_algorithms = [algorithm_class(tar_dataset.input_shape, tar_dataset.num_classes, None, hparams) for i in range(len(train_loaders_list))]
            # 此处只是选定了第一个为目标任务，后续多任务可能需要遍历
            # is_targets = [i==args.test_envs[0] for i in range(len(train_loaders_list))] # 可以自主选定哪个是目标任务
            # 由于在split_outin_and_get_loaders中已经将目标任务放在了最前，所以直接取第一个即可！！
            # 其后的数据集按源任务顺序存放！！
            checkpoint_valses = [collections.defaultdict(lambda: []) for i in range(len(train_loaders_list))]
            logger.info('Training started')

            with open(csv_writing_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                loss_name = [f"tar_loss_env{args.test_envs[0]}"]
                acc_name = [f"tar_acc_env{args.test_envs[0]}"]
                writer.writerow(["Epoch", "real_alltra_nums"]+ loss_name + acc_name )
                file.flush()    

                algorithm = all_algorithms[0]
                train_loader = train_loaders_list[0]
                eval_loader = eval_loaders_list[0]
                eval_loader_name = eval_loader_names[0]
                checkpoint_vals = checkpoint_valses[0]
                logger.info(f"loader batch size: {hparams['batch_size']}")
                
                train_epoch = 30
                for epoch in range(train_epoch):
                    running_loss = []
                    models_acc = []
                    # import pdb; pdb.set_trace()
                    algorithm.to(device)
                    each_algorithm_loss = 0.0
                    
                    logger.info(f"start tar_pcls:{tar_pcls} fisher_computem epoch: {epoch}")
                    for j, (x, y) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Env {args.test_envs[0]} Epoch {epoch}"):
                        batch_start_time = time.time()
                        minibatches = [(x.to(device), y.to(device))]
                        update_start_time = time.time()
                        batch_vals = algorithm.update(minibatches)
                        each_algorithm_loss += batch_vals['loss']
                        # logger.info(f"Step {j} after update took {time.time() -update_start_time:.2f}s")
                        checkpoint_vals['batch_time'].append(time.time() - batch_start_time)
                        # loss和penalty
                        for key, val in batch_vals.items():
                            checkpoint_vals[key].append(val)

                    each_algorithm_loss /= len(train_loader)
                    running_loss.append(each_algorithm_loss)

                    target_sample_size = in_splits_num
                    batch_per_epoch = target_sample_size/hparams['batch_size']
                    results = {
                        'epoch': epoch,
                    }
                    for key, val in checkpoint_vals.items():
                        # 把输出改成了平均值
                        results[key] = np.mean(val)

                    each_acc_start_time = time.time()
                    acc = misc.accuracy(algorithm, eval_loader, device)
                    # acc = 0.1
                    models_acc.append(acc)
                    print(f"each acc {args.test_envs[0]} val took {time.time() - each_acc_start_time:.2f}s")
                    results[eval_loader_name+'_acc'] = acc
                
                    # 已经分配了多少！！
                    results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)
                    results_keys = sorted(results.keys())
                    # 先包含了行头！！
                    last_results_keys = None
                    if results_keys != last_results_keys:
                        misc.print_row(results_keys, colwidth=12)
                        last_results_keys = results_keys
                    misc.print_row([results[key] for key in results_keys],
                        colwidth=12)
                    results.update({
                        'hparams': hparams,
                        'args': vars(args)
                    })
                
                    # 绘画csv表格
                    formatted_all_train_samples_size = [int(final_train_all_samples_num)]
                    formatted_loss = [f"{float(val)}" for val in running_loss]
                    formatted_acc = [f"{float(val):.4f}" for val in models_acc]
                    writer.writerow([epoch] + formatted_all_train_samples_size + formatted_loss + formatted_acc)
                    file.flush()
                writer.writerow(["done"])
                file.flush()