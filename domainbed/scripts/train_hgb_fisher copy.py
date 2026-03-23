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
import ast
import csv

logger = logging.getLogger()
time_start = time.time()

def save_checkpoint(filename, algorithm, dataset, hparams, args):
    if args.skip_model_save:
        return
    save_dict = {
        "args": vars(args),
        "model_input_shape": dataset.input_shape,
        "model_num_classes": dataset.num_classes,
        "model_num_domains": None,
        "model_hparams": hparams,
        "model_dict": algorithm.state_dict()
    }
    torch.save(save_dict, os.path.join(args.output_dir, filename))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    # 原图像路径
    parser.add_argument('--data_dir', type=str)
    # 数据集的名称、类别
    parser.add_argument('--dataset', type=str, default="RotatedMNIST")
    # 测试什么算法（模块）
    parser.add_argument('--algorithm', type=str, default="ERM")
    # 任务类型，一定从三个中选择
    parser.add_argument('--task', type=str, default="domain_generalization",
        choices=["domain_generalization", "domain_adaptation"])
    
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

    parser.add_argument('--nworkers', type=int)
    args = parser.parse_args()
    args.target_perclass_list = ast.literal_eval(args.target_perclass_list)

    current_file_path = os.path.abspath(__file__)
    log_dir = f"{args.coding_dirname}/pretrained_log/{os.path.basename(current_file_path).split('.')[0]}"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # 配置日志记录
    logging.basicConfig(
        level=logging.INFO,  # 设置日志级别
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 设置日志格式
        handlers=[
            logging.FileHandler(f"{log_dir}/uptoep{args.full_epoch}_{args.result_name}.log"),  # 将日志写入文件
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    
    save_directory=f'{args.coding_dirname}/{os.path.basename(current_file_path).split(".")[0]}/uptoep{args.full_epoch}_sd{args.seed}'
    # for i in args.target_perclass_list:
    #     if os.path.exists(os.path.join(save_directory, f"target_perclass_{i}")):
    #         print(f"The model target_perclass_{i} has been trained, please change the seed value")
    #         logger.info(f"Them model{args} and target_perclass_{i} has been trained, please change the seed value")
    #         sys.exit()
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    logger.info(f"Start to parse arguments:{args}")

    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.
    # 训练开始的step！
    start_step = 0
    # 算法checkpoint
    algorithm_dict = None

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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    
    if args.dataset in vars(datasets):
        src_perclass = args.src_perclass
        target_perclass = args.target_perclass_list[0]
        src_dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs, hparams, src_perclass, None, logger, args.nworkers, is_src=True)
    else:
        raise NotImplementedError

    # import pdb; pdb.set_trace()
    # 此时还未加入目标任务数据，后续extend加入
    in_splits, out_splits, in_splits_num, train_loaders_list, eval_loaders_list = misc.split_outin_and_get_loaders(src_dataset, hparams, args)
    logger.info('Source Data loaders created')
    # 目标test领域才有uda数据（有三个），其他只有两个
    
    ########################hgb hack########################
    for tar_perclass in args.target_perclass_list:
        tar_dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs, hparams, None, tar_perclass, logger, args.nworkers, is_src=False)
        in_splits_tar, out_splits_tar, in_splits_num_tar, train_loaders_list_tar, eval_loaders_list_tar = misc.split_outin_and_get_loaders(tar_dataset, hparams, args)
        in_splits += in_splits_tar
        out_splits += out_splits_tar
        train_loaders_list += train_loaders_list_tar
        eval_loaders_list += eval_loaders_list_tar

        eval_loader_names = ['src_env{}_out'.format(i)
            for i in range(len(out_splits)-1)]
        eval_loader_names += ['tar_env{}_out'.format(len(out_splits)-1)]
    
        algorithm_class = algorithms.get_algorithm_class(args.algorithm)
        # import pdb; pdb.set_trace()
        all_algorithms = [algorithm_class(tar_dataset.input_shape, tar_dataset.num_classes, None, hparams) for i in range(len(train_loaders_list))]
        # 此处只是选定了第一个为目标任务，后续多任务可能需要遍历
        is_targets = [i==args.test_envs[0] for i in range(len(train_loaders_list))] # 可以自主选定哪个是目标任务
        checkpoint_valses = [collections.defaultdict(lambda: []) for i in range(len(train_loaders_list))]
        starts_step = [0] * len(train_loaders_list)
        src_tasks_num = len(train_loaders_list)-1

        logger.info('Training started')
        start_all_step_time = time.time()

        with open(f'{save_directory}/{args.result_name}_computem.csv', mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Epoch","M_optimal","Alpha1","Alpha2","Alpha3","Alpha4","Alpha5",\
                            "Loss_1","Loss_2","Loss_3","Loss_4", "Loss_5","Loss_6",\
                                "Acc_1", "Acc_2", "Acc_3", "Acc_4", "Acc_5","Acc_6", \
                                    "model_sumdiff", "m1", "m2","m3","m4","m5"])
            file.flush()    

            A_list = []
            distribution_of_alpha_list = []
            trace_term_list = []
            optimal_m_multis_list = []
            m_optimal_list = []
            models_acc_list = []
            model_sumdiff_list = []

            for epoch in range(args.full_epoch):
                algorithms_params = []

                running_loss = []
                models_acc = []

                for i, (algorithm, train_loader, eval_loader, eval_loader_name, is_target, checkpoint_vals, start_step) in enumerate(zip(
                    all_algorithms, train_loaders_list, eval_loaders_list, eval_loader_names, is_targets, checkpoint_valses, starts_step)):
                    
                    algorithm.to(device)
                    each_algorithm_loss = 0.0
                    logger.info(f"loader batch size: {hparams['batch_size']}")

                    for j, (x, y) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Env {i} Epoch {epoch}"):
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
                    last_results_keys = None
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
                    print(f"Step each acc {i} val took {time.time() - each_acc_start_time:.2f}s")
                    results[eval_loader_name+'_acc'] = acc
                
                    # 已经分配了多少！！
                    results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)
                    results_keys = sorted(results.keys())
                    # 先包含了行头！！
                    if results_keys != last_results_keys:
                        misc.print_row(results_keys, colwidth=12)
                        last_results_keys = results_keys
                    misc.print_row([results[key] for key in results_keys],
                        colwidth=12)
                    results.update({
                        'hparams': hparams,
                        'args': vars(args)
                    })
                    epochs_path = os.path.join(args.output_dir, 'results.jsonl')
                    with open(epochs_path, 'a') as f:
                        f.write(json.dumps(results, sort_keys=True) + "\n")
                    algorithm_dict = algorithm.state_dict()
                    checkpoint_vals = collections.defaultdict(lambda: [])
                    if args.save_model_every_checkpoint:
                        save_checkpoint(f'model_step{i}.pkl', algorithm, tar_dataset, hparams, args)
                    
                    # for check fisher infomation
                    algorithm_params = torch.cat([x.view(-1) for x in algorithm.parameters()])
                    algorithms_params.append(algorithm_params)
                    if is_target:
                        # 此处放入的train_minibatched_iterator可能与上述使用的不同！！
                        fisher_info_vector_list, d_dimension = misc.get_target_fisher_info(
                            algorithm, train_loader, device, args.target_perclass_list, src_tasks_num, logger)
                    
                model_param_diff_kdim, A, min_distribution_of_alpha, min_trace_term, optimal_m_multis, m_optimal = misc.get_multis_optimal_m(
                    is_targets, src_tasks_num, in_splits_num, algorithms_params, fisher_info_vector_list, target_sample_size, device, logger, args)
                
                # 绘画csv表格
                formatted_loss = [f"{float(val)}" for val in running_loss]
                formatted_acc = [f"{float(val):.4f}" for val in models_acc]
                formatted_m = [round(int(m_optimal))]
                formatted_alpha = [f"{float(val):.4f}" for val in min_distribution_of_alpha]
                formatted_model_sumdiff = [f"{float(torch.sum(model_param_diff_kdim))}" ]
                formatted_trace_term = [f"{float(val):.4f}" for val in min_trace_term]
                formatted_optimal_m_multis = [f"{round(int(val))}" for val in optimal_m_multis]
                writer.writerow([epoch+1]+formatted_m+formatted_alpha+formatted_loss+formatted_acc+formatted_model_sumdiff+formatted_trace_term+formatted_optimal_m_multis)
                file.flush()

                A = { epoch+1 : tensor_to_list(A) }
                distribution_of_alpha = {epoch+1 :tensor_to_list(min_distribution_of_alpha)}
                trace_term = {epoch+1 :tensor_to_list(min_trace_term)}
                optimal_m_multis = {epoch+1 :tensor_to_list(optimal_m_multis)}
                m_optimal = {epoch+1 :tensor_to_list(m_optimal)}
                models_acc = {epoch+1 :tensor_to_list(models_acc)}
                model_sumdiff = {epoch+1 :tensor_to_list(torch.sum(model_param_diff_kdim))}

                A_list.append(A)
                distribution_of_alpha_list.append(distribution_of_alpha)
                trace_term_list.append(trace_term)
                optimal_m_multis_list.append(optimal_m_multis)
                m_optimal_list.append(m_optimal)
                models_acc_list.append(models_acc)
                model_sumdiff_list.append(model_sumdiff)

        # 将模型参数和准确率保存为 JSON 文件
        with open(f'{save_directory}/A_info.json', 'w') as f:
            json.dump(A_list, f, indent=4)
        with open(f'{save_directory}/distribution_of_alpha_info.json', 'w') as f:
            json.dump(distribution_of_alpha_list, f, indent=4)
        with open(f'{save_directory}/trace_term_info.json', 'w') as f:
            json.dump(trace_term_list, f, indent=4)
        with open(f'{save_directory}/optimal_m_multis_info.json', 'w') as f:
            json.dump(optimal_m_multis_list, f, indent=4)
        with open(f'{save_directory}/m_optimal_info.json', 'w') as f:
            json.dump(m_optimal_list, f, indent=4)
        with open(f'{save_directory}/models_acc.json', 'w') as f:
            json.dump(models_acc_list, f, indent=4)
        with open(f'{save_directory}/model_sumdiff.json', 'w') as f:
            json.dump(model_sumdiff_list, f, indent=4)
        
        with open(os.path.join(args.output_dir, 'done'), 'w') as f:
            f.write('done')
