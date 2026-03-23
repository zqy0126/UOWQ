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
            src_perclass = args.src_perclass
            # import pdb; pdb.set_trace()
            src_dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs[0], hparams, src_perclass, None, logger, args,None,None,is_src=True)
            # import pdb; pdb.set_trace()
            # 此时还未加入目标任务数据，后续extend加入
            in_splits_num = [len(split) for split in src_dataset.train_datasets]
            train_loaders_list, eval_loaders_list = misc.only_get_loaders(src_dataset, hparams, args)
            logger.info('Source Data loaders created')
            # 目标test领域才有uda数据（有三个），其他只有两个

            # for tar_perclass in args.target_perclass_list:
            tar_dataset = vars(datasets)[args.dataset](args.data_dir,
                args.test_envs[0], hparams, None, tar_pcls, logger, args, None, None, is_src=False)
            for i in range(len(train_loaders_list)):
                logger.info(f"Env src {src_envs[i]} has {in_splits_num[i]} samples")
                logger.info(f"Env src {src_envs[i]} has {len(train_loaders_list[i])} batches")
                logger.info(f"Env src {src_envs[i]} has {len(eval_loaders_list[i])} eval batches")
            in_splits_num.insert(args.test_envs[0],len(tar_dataset.train_datasets[0]))
            train_loaders_list_tar, eval_loaders_list_tar = misc.only_get_loaders(tar_dataset, hparams, args)
            train_loaders_list.insert(args.test_envs[0], train_loaders_list_tar[0])
            eval_loaders_list.insert(args.test_envs[0], eval_loaders_list_tar[0])

            logger.info(f"Env tar {args.test_envs[0]} has {in_splits_num[args.test_envs[0]]} samples")
            logger.info(f"Env tar {args.test_envs[0]} has {len(train_loaders_list[args.test_envs[0]])} batches")
            logger.info(f"Env tar {args.test_envs[0]} has {len(eval_loaders_list[args.test_envs[0]])} eval batches")
            eval_loader_names = [f'src_real_env{i}_in' if i != args.test_envs[0]  \
                                else f'tar_real_env{i}_in' for i in range(len(train_loaders_list))]
        
            algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            all_algorithms = [algorithm_class(tar_dataset.input_shape, tar_dataset.num_classes, None, hparams) for i in range(len(train_loaders_list))]
            # 此处只是选定了第一个为目标任务，后续多任务可能需要遍历
            # is_targets = [i==args.test_envs[0] for i in range(len(train_loaders_list))] # 可以自主选定哪个是目标任务
            # 由于在split_outin_and_get_loaders中已经将目标任务放在了最前，所以直接取第一个即可！！
            # 其后的数据集按源任务顺序存放！！
            is_targets = [False if i != args.test_envs[0] else True for i in range(len(train_loaders_list))]
            checkpoint_valses = [collections.defaultdict(lambda: []) for i in range(len(train_loaders_list))]
            src_tasks_num = len(train_loaders_list)-1

            logger.info('Training started')

            with open(csv_writing_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                loss_name = [f"tar_loss_env{args.test_envs[0]}"]
                acc_name = [f"tar_acc_env{args.test_envs[0]}"]
                alpha_name = [f"alpha_env{i}" for i in range(6) if i != args.test_envs[0]]
                m_name = [f"m_env{i}" for i in range(6) if i != args.test_envs[0]]
                src_sub_tar_diffs_name = [f"srcenv{i}-tar_diffs" for i in range(6) if i != args.test_envs[0]]
                src_sub_tar_pow2_diffs_name = [f"srcenv{i}-tar_pow2diffs" for i in range(6) if i != args.test_envs[0]]
                writer.writerow(["Epoch","M_optimal"]+alpha_name+loss_name+acc_name\
                                        +["model_sumdiff", "min_trace_term"]+m_name+src_sub_tar_diffs_name+src_sub_tar_pow2_diffs_name)
                file.flush()    

                A_list = []
                distribution_of_alpha_list = []
                trace_term_list = []
                optimal_m_multis_list = []
                m_optimal_list = []
                models_acc_list = []
                model_sumdiff_list = []

                algorithm = all_algorithms[args.test_envs[0]]
                train_loader = train_loaders_list[args.test_envs[0]]
                eval_loader = eval_loaders_list[args.test_envs[0]]
                eval_loader_name = eval_loader_names[args.test_envs[0]]
                checkpoint_vals = checkpoint_valses[args.test_envs[0]]
                # import pdb; pdb.set_trace()
                src_epoch_info = pd.read_csv(f"{args.coding_dirname}/{args.presrc_path.split('.')[-1]}/tarenv{args.test_envs[0]}_trainbc{hparams['batch_size']}_uptoep30_sd{args.seed}_srcbc1000/{args.result_name}_pre_srcmodels.csv") 
                Acc_srcenv_list = [src_epoch_info[f'Acc_{i}'].values for i in src_envs]
                
                max_acc_epoch_list = [np.argmax(Acc_srcenv) for Acc_srcenv in Acc_srcenv_list]
                logger.info(f"Max acc epoch list: {max_acc_epoch_list}")
                pretrained_model =[
                    f"{args.coding_dirname}/{args.presrc_path.split('.')[-1]}/tarenv{args.test_envs[0]}_trainbc{hparams['batch_size']}_uptoep30_sd{args.seed}_srcbc1000/modelenv{i}_ep{epoch}.pt" for (i,epoch) in zip(src_envs,max_acc_epoch_list)
                ]
                src_loaded_algorithms = []
                # import pdb; pdb.set_trace()
                for i in range(5):
                    all_algorithms[src_envs[i]].load_state_dict(torch.load(pretrained_model[i]))
                    src_loaded_algorithms.append(all_algorithms[src_envs[i]])
                src_algorithms_params = [torch.cat([x.view(-1) for x in src_algorithm.parameters()]).to(device) for src_algorithm in src_loaded_algorithms]

                for epoch in range(args.full_epoch):
                    running_loss = []
                    models_acc = []
                    algorithms_params = src_algorithms_params

                    # import pdb; pdb.set_trace()
                    algorithm.to(device)
                    each_algorithm_loss = 0.0
                    logger.info(f"loader batch size: {hparams['batch_size']}")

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

                    target_sample_size = in_splits_num[args.test_envs[0]]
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
                    # import pdb; pdb.set_trace()
                    epochs_path = os.path.join(args.output_dir, 'results.jsonl')
                    with open(epochs_path, 'a') as f:
                        f.write(json.dumps(results, sort_keys=True) + "\n")
                    algorithm_dict = algorithm.state_dict()
                    checkpoint_vals = collections.defaultdict(lambda: [])
                    # for check fisher infomation
                    algorithm_params = torch.cat([x.view(-1) for x in algorithm.parameters()])
                    # 此处放入的train_minibatched_iterator可能与上述使用的不同！！
                    algorithms_params.insert(args.test_envs[0], algorithm_params)
                
                    model_param_diff_kdim, A, min_distribution_of_alpha, min_trace_term, optimal_m_multis, m_optimal, each_model_param_diffs, each_model_pow2_param_diffs = misc.fisher_and_get_multis_optimal_m(
                        algorithm, train_loader, is_targets, src_tasks_num, in_splits_num, algorithms_params, target_sample_size, device, logger, args)
                
                    # 绘画csv表格
                    formatted_loss = [f"{float(val)}" for val in running_loss]
                    formatted_acc = [f"{float(val):.4f}" for val in models_acc]
                    formatted_m = [round(int(m_optimal))]
                    formatted_alpha = [f"{float(val):.4f}" for val in min_distribution_of_alpha]
                    formatted_model_sumdiff = [f"{float(torch.sum(model_param_diff_kdim))}" ]
                    formatted_trace_term = [f"{float(val):.4f}" for val in min_trace_term]
                    formatted_optimal_m_multis = [f"{round(int(val))}" for val in optimal_m_multis]
                    # import pdb; pdb.set_trace()
                    formatted_each_model_param_diffs = [f"{float(val)}" for val in each_model_param_diffs]
                    formatted_each_model_pow2_param_diffs = [f"{float(val)}" for val in each_model_pow2_param_diffs]
                    writer.writerow([epoch]+formatted_m+formatted_alpha+formatted_loss+formatted_acc+formatted_model_sumdiff+formatted_trace_term+formatted_optimal_m_multis+formatted_each_model_param_diffs + formatted_each_model_pow2_param_diffs)
                    file.flush()
                writer.writerow(["done"])
                file.flush()

                    # A = { epoch+1 : tensor_to_list(A) }
                    # distribution_of_alpha = {epoch+1 :tensor_to_list(min_distribution_of_alpha)}
                    # trace_term = {epoch+1 :tensor_to_list(min_trace_term)}
                    # optimal_m_multis = {epoch+1 :tensor_to_list(optimal_m_multis)}
                    # m_optimal = {epoch+1 :tensor_to_list(m_optimal)}
                    # models_acc = {epoch+1 :tensor_to_list(models_acc)}
                    # model_sumdiff = {epoch+1 :tensor_to_list(torch.sum(model_param_diff_kdim))}

                    # A_list.append(A)
                    # distribution_of_alpha_list.append(distribution_of_alpha)
                    # trace_term_list.append(trace_term)
                    # optimal_m_multis_list.append(optimal_m_multis)
                    # m_optimal_list.append(m_optimal)
                    # models_acc_list.append(models_acc)
                    # model_sumdiff_list.append(model_sumdiff)

                # # 将模型参数和准确率保存为 JSON 文件
                # with open(f'{save_directory}/A_info.json', 'w') as f:
                #     json.dump(A_list, f, indent=4)
                # with open(f'{save_directory}/distribution_of_alpha_info.json', 'w') as f:
                #     json.dump(distribution_of_alpha_list, f, indent=4)
                # with open(f'{save_directory}/trace_term_info.json', 'w') as f:
                #     json.dump(trace_term_list, f, indent=4)
                # with open(f'{save_directory}/optimal_m_multis_info.json', 'w') as f:
                #     json.dump(optimal_m_multis_list, f, indent=4)
                # with open(f'{save_directory}/m_optimal_info.json', 'w') as f:
                #     json.dump(m_optimal_list, f, indent=4)
                # with open(f'{save_directory}/models_acc.json', 'w') as f:
                #     json.dump(models_acc_list, f, indent=4)
                # with open(f'{save_directory}/model_sumdiff.json', 'w') as f:
                #     json.dump(model_sumdiff_list, f, indent=4)
                
                # with open(os.path.join(args.output_dir, 'done'), 'w') as f:
                #     f.write('done')
