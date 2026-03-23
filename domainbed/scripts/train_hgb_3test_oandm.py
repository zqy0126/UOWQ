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
    parser.add_argument('--env_add_nums_list', type=str)

    parser.add_argument('--otherpoint_list', type=str)
    parser.add_argument('--computem_path', type=str)

    parser.add_argument('--nworkers', type=int)

    args = parser.parse_args()
    args.target_perclass_list = json.loads(args.target_perclass_list)
    args.otherpoint_list = json.loads(args.otherpoint_list)

    if args.otherpoint_list[0] != "all":
        logger.info(f"Them first test type is not 'all', please change the test type make 'all' first!")
        sys.exit()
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
    log_dir = f"{args.coding_dirname}/test_oandm_log/trainbc{hparams['batch_size']}_{os.path.basename(current_file_path).split('.')[0]}"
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
    all_csv_files_path_list = []
    save_directory=f"{args.coding_dirname}/{os.path.basename(current_file_path).split('.')[0]}/tarenv{args.test_envs[0]}_trainbc{hparams['batch_size']}_uptoep{args.full_epoch}_sd{args.seed}"
    for tar_pcls in args.target_perclass_list:
        sub_save_directory = f"{save_directory}/target_perclass_{tar_pcls}"
        os.makedirs(sub_save_directory, exist_ok=True)
        logger.info(f"Start to parse arguments:{args}")

        csv_files_path = f"{args.coding_dirname}/{args.computem_path.split('.')[-1]}/tarenv{args.test_envs[0]}_trainbc{hparams['batch_size']}_uptoep{args.full_epoch}_sd{args.seed}/target_perclass_{tar_pcls}/{args.result_name}_computem.csv"
        computem_csv = pd.read_csv(csv_files_path)
        # 除掉最后一行done
        computem_csv = computem_csv[:-1]

        m_optimal_list = computem_csv['M_optimal'].values
        src_alpha_list = [computem_csv[f"alpha_env{i}"] for i in range(6) if i != args.test_envs[0]]
        src_m_list = [computem_csv[f"m_env{i}"] for i in range(6) if i != args.test_envs[0]]
        acc1_list = computem_csv[f'tar_acc_env{args.test_envs[0]}'].values

        max_acc_index = np.argmax(acc1_list)
        max_acc = acc1_list[max_acc_index]
        m_optimal = m_optimal_list[max_acc_index]
        best_alpha_list = [src_alpha_list[i][max_acc_index] for i in range(len(src_alpha_list))]
        
        m_is_equal_to_all = False
        # begin to test
        for test in args.otherpoint_list:
            temp_result_path = f'{sub_save_directory}/{args.result_name}_test{test}_tpcls{tar_pcls}_test.csv'
            if test == "all":
                # 让改result_name只对非all有效，因为all的结果影响变量只有bc，和目标使用量！
                temp_result_path = f'{sub_save_directory}/testall_tpcls{tar_pcls}_test.csv'
                alltest_may_path = temp_result_path

            # 目标任务自己0迁移
            # alpha只有在用m值时有意义，所以其他m都是无意义的
            # import pdb; pdb.set_trace()
            best_m_list = [src_m_list[i][max_acc_index] for i in range(len(src_m_list))]
            env_add_nums_list = best_m_list
            # 注意用insert会在原地修改！！也会直接修改best_m_list！！所以需要重新给best_m_list赋值！！
            env_add_nums_list.insert(args.test_envs[0], 0)

            # test for dynamic!!
            # env_add_nums_list= [0,0,57914,0,0,0]
            # import pdb; pdb.set_trace()
            logger.info(f"Test point {test}")
            src_perclass = args.src_perclass

            combined_tar_dataset = vars(datasets)[args.dataset](args.data_dir,
                args.test_envs[0], hparams, src_perclass, tar_pcls, logger, args, env_add_nums_list, test, is_src=False)
            
            final_train_all_samples_num = combined_tar_dataset.final_train_all_samples_num
            algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            algorithm = algorithm_class(combined_tar_dataset.input_shape, combined_tar_dataset.num_classes, None, hparams) 
            checkpoint_vals = collections.defaultdict(lambda: [])
            
            if test == "m":
                if os.path.exists(alltest_may_path) and misc.check_done_marker(alltest_may_path):
                    alltest_final_train_all_samples_num = pd.read_csv(alltest_may_path, header=None).iloc[1, 2]
                    if alltest_final_train_all_samples_num == final_train_all_samples_num:
                        logger.info(f"Test point m has the same samples size of all has been tested, skip")
                        m_is_equal_to_all = True
                        continue
                else:
                    logger.info(f"Test point all has not been tested, error happened")
                    sys.exit()
            
            if test != "m":
                env_add_nums_list = combined_tar_dataset.add_env_nums_list

            if misc.check_done_marker(temp_result_path):
                logger.info(f"Test point {test} has been tested, skip")
                continue
            else:
                with open(temp_result_path, 'w') as file:
                    # 清空！
                    pass
                
            # import pdb; pdb.set_trace()
            # 此时还未加入目标任务数据，后续extend加入
            in_splits_num = len(combined_tar_dataset.train_datasets[0])
            train_loaders_list, eval_loaders_list = misc.only_get_loaders(combined_tar_dataset, hparams, args)
            # import pdb; pdb.set_trace()
            train_loader = train_loaders_list[0]
            eval_loader = eval_loaders_list[0]
            logger.info('Source Data loaders created')
            # 目标test领域才有uda数据（有三个），其他只有两个
            
            ########################hgb hack########################
            logger.info(f"Combined tar has {in_splits_num} samples")
            logger.info(f"Combined tar has {len(train_loader)} batches")
            logger.info(f"Combined tar has {len(eval_loader)} eval batches")
            eval_loader_names = 'tar_real_env{}_out'.format(args.test_envs[0])

            # algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            # import pdb; pdb.set_trace()
            # algorithm = algorithm_class(combined_tar_dataset.input_shape, combined_tar_dataset.num_classes, None, hparams) 
            # checkpoint_vals = collections.defaultdict(lambda: []) 

            # import pdb; pdb.set_trace()

            logger.info('Training started')
            with open(temp_result_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                alpha_name = [f"alpha_env{i}" for i in range(6) if i != args.test_envs[0]]
                m_name = [f"m_env{i}" for i in range(6)]
                writer.writerow(["Epoch","M_optimal","all_train_samples_size"]+ m_name + alpha_name +["Loss_tar","Acc_tar"])
                file.flush()    
                logger.info(f"loader batch size: {hparams['batch_size']}")
                for epoch in range(15):
                    running_loss = []
                    models_acc = []
                    # import pdb; pdb.set_trace()
                    algorithm.to(device)
                    each_algorithm_loss = 0.0
                    # import pdb; pdb.set_trace()
                    for j, (x, y) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Combined tar Epoch {epoch}"):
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
                    print(f"Combined tar val took {time.time() - each_acc_start_time:.2f}s")
                    results[ eval_loader_names+'_acc'] = acc
                
                    # 已经分配了多少！！
                    results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)
                    results_keys = sorted(results.keys())
                    last_results_keys=None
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
                    
                    # import pdb; pdb.set_trace()
                    # 绘画csv表格
                    formatted_loss = [f"{float(val)}" for val in running_loss]
                    formatted_acc = [f"{float(val):.4f}" for val in models_acc]
                    formatted_m = [round(int(sum(env_add_nums_list)))]
                    formatted_all_train_samples_size = [int(final_train_all_samples_num)]
                    formatted_alpha = [f"{float(val):.4f}" for val in best_alpha_list]
                    formatted_optimal_m_multis = [f"{round(int(val))}" for val in env_add_nums_list]
                    writer.writerow([epoch]+formatted_m+formatted_all_train_samples_size+formatted_optimal_m_multis+formatted_alpha+formatted_loss+formatted_acc)
                    file.flush()
                writer.writerow(["done"])
                file.flush()            
        import glob
        final_list = []
        # import pdb; pdb.set_trace()
        combined_data = pd.concat([pd.Series(["Epoch"]),pd.Series(range(args.full_epoch))],axis=0)
        combined_data.reset_index(drop=True, inplace=True)
        test_none_acc = pd.concat([pd.Series(["test_none"]),pd.Series(acc1_list)],axis=0)
        test_none_acc.reset_index(drop=True, inplace=True)
        combined_data = pd.concat([combined_data, test_none_acc], axis=1, ignore_index=True)

        # 查找所有的 CSV 文件
        csv_files = glob.glob(os.path.join(sub_save_directory,"*.csv"))
        # import pdb; pdb.set_trace()
        if not m_is_equal_to_all:
            for csv_file in csv_files:
                test_name = os.path.basename(csv_file).split("_")[-3]
                # 读取 CSV 文件
                data = pd.read_csv(csv_file, header=None)
                data = data[:-1]
                # 将读取的数据添加到 all_data 中
                acc_column = data.iloc[1:, -1]
                acc_with_name = pd.concat([pd.Series([test_name]), acc_column], axis=0).reset_index(drop=True)
                combined_data = pd.concat([combined_data, acc_with_name], axis=1, ignore_index=True)
        else:
            m_acc_list = None
            for csv_file in csv_files:
                test_name = os.path.basename(csv_file).split("_")[-3]
                # 读取 CSV 文件
                data = pd.read_csv(csv_file, header=None)
                # 将读取的数据添加到 all_data 中
                acc_column = data.iloc[1:, -1]
                if test_name == "testall":
                    m_acc_list = acc_column
                acc_with_name = pd.concat([pd.Series([test_name]), acc_column], axis=0).reset_index(drop=True)
                combined_data = pd.concat([combined_data, acc_with_name], axis=1, ignore_index=True)
            acc_with_name = pd.concat([pd.Series(["testm"]), m_acc_list], axis=0).reset_index(drop=True)
            combined_data = pd.concat([combined_data, acc_with_name], axis=1, ignore_index=True)
        combined_data.to_csv(f'{sub_save_directory}/combined_{args.result_name}.csv', index=False, header=False)


