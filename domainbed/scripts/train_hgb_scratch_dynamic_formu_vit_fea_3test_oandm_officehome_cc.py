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
import copy 
import pandas as pd
import math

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
    # parser.add_argument('--full_epoch', type=int)
    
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

    parser.add_argument('--target_perclass_list', type=str)
    parser.add_argument('--src_perclass', type=int)
    parser.add_argument('--dataset_type', type=str, default=-1)
    parser.add_argument('--env_add_nums_list', type=str)
    parser.add_argument('--lamda', type=float)

    parser.add_argument('--otherpoint_list', type=str)
    parser.add_argument('--presrc_path',type=str)

    parser.add_argument('--impor_args_m',type=str)
    parser.add_argument('--impor_args_a',type=str)
    parser.add_argument('--impor_args_n',type=str)
    parser.add_argument('--ckp_frequency', type=int)
    parser.add_argument('--pre_epoch', type=int, default=20)
    parser.add_argument('--max_epoch', type=int)
    parser.add_argument('--epoch_patience', type=int)
    parser.add_argument('--batch_size', type=int)

    parser.add_argument('--vit_type', type=str)
    parser.add_argument('--res_type', type=str)

    parser.add_argument('--nworkers', type=int)
    parser.add_argument('--src_ratio_list', type=str, default=None)

    args = parser.parse_args()
    args.target_perclass_list = json.loads(args.target_perclass_list)
    args.impor_args_m = json.loads(args.impor_args_m)
    args.impor_args_a = json.loads(args.impor_args_a)
    args.impor_args_n = json.loads(args.impor_args_n)
    args.otherpoint_list = json.loads(args.otherpoint_list)
    if args.src_ratio_list is not None:
        args.src_ratio_list = json.loads(args.src_ratio_list)
        
    # import pdb; pdb.set_trace()
    if args.hparams_seed == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    else:
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
            misc.seed_hash(args.hparams_seed, args.trial_seed))

    random.seed(args.hparams_seed)
    np.random.seed(args.hparams_seed)
    torch.manual_seed(args.hparams_seed)
    torch.cuda.manual_seed(args.hparams_seed)
    torch.cuda.manual_seed_all(args.hparams_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    if args.hparams:
        # hparams.update(json.loads(args.hparams))
        try:
            with open(args.hparams, 'r') as f:
                file_hparams = json.load(f)
                hparams.update(file_hparams)
        except Exception as e:
            print(f"Error loading JSON file: {e}")
            exit(1)

    src_envs = [i for i in range(4) if i != args.test_envs[0]]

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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    output_dir = args.output_dir
    current_file_path = os.path.abspath(__file__)
    code_name = os.path.basename(current_file_path).split('.')[0]
    impor_args_m = args.impor_args_m
    impor_args_a = args.impor_args_a
    impor_args_n = args.impor_args_n

    m_filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_m}
    a_filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_a}
    n_filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_n}
    m_filtered_args = "_".join([f"{k}v{v}" for k, v in m_filtered_nargs_dict.items()])
    a_filtered_args = "_".join([f"{k}v{v}" for k, v in a_filtered_nargs_dict.items()])
    n_filtered_args = "_".join([f"{k}v{v}" for k, v in n_filtered_nargs_dict.items()])

    all_csv_files_path_list = []
    # import pdb; pdb.set_trace()

    tmp_dataset = vars(datasets)[args.dataset](root=args.data_dir,test_envs=args.test_envs[0], 
    hparams=hparams, src_perclass=args.src_perclass, target_perclass=1, logger=logger, 
    args=args, add_env_nums_list=[0]*(len(src_envs)+1), test="m", is_src=False)

    dataset_input_shape = tmp_dataset.input_shape
    dataset_num_classes = tmp_dataset.num_classes
    del tmp_dataset
    tmp_algorithm = algorithms.get_algorithm_class(args.algorithm)
    tmp_algorithm = tmp_algorithm(dataset_input_shape, dataset_num_classes, None, hparams)
    tmp_algorithm.to(device)
    x = torch.randn(1, 3, 224, 224)
    y = torch.as_tensor([1])
    _, notnone_grads_idx = tmp_algorithm.update_for_fisher([(x.to(device), y.to(device))])
    # import pdb; pdb.set_trace()
    del tmp_algorithm, x

    for tar_pcls in args.target_perclass_list:
        circle_param = f"target_perclass_{tar_pcls}"
        
        # import pdb; pdb.set_trace()
        for test in args.otherpoint_list:
            if test == "none":
                args.ckp_frequency = 20
                filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_n}
                filtered_args = "_".join([f"{k}v{v}" for k, v in filtered_nargs_dict.items()])
            elif test == "all":
                args.ckp_frequency = 20
                filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_a}
                filtered_args = "_".join([f"{k}v{v}" for k, v in filtered_nargs_dict.items()])
            else:
                args.ckp_frequency = 20
                filtered_nargs_dict = {k: v for k, v in vars(args).items() if k in impor_args_m}
                filtered_args = "_".join([f"{k}v{v}" for k, v in filtered_nargs_dict.items()])
            if test != "all" and test != "none":
                log_dir = f"{output_dir}/log_file/{code_name}/{filtered_args}"
                table_dir = f"{output_dir}/table_file/{code_name}/{filtered_args}"
                ckp_dir = f"{output_dir}/ckp_file/{code_name}/{filtered_args}"
            else:
                log_dir = f"{output_dir}/log_file/{filtered_args}"
                table_dir = f"{output_dir}/table_file/{filtered_args}"
                ckp_dir = f"{output_dir}/ckp_file/{filtered_args}" 
            final_csv_dir, final_ckp_dir = f"{table_dir}/{circle_param}/test{test}", f"{ckp_dir}/{circle_param}/test{test}"
            
            os.makedirs(final_csv_dir, exist_ok=True)
            os.makedirs(final_ckp_dir, exist_ok=True)

            # current_file_path = os.path.abspath(__file__)
            logger.info(f"Current file path: {current_file_path}")
            os.makedirs(log_dir, exist_ok=True)
            # 配置日志记录
            logging.basicConfig(
                level=logging.INFO,  # 设置日志级别
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',  # 设置日志格式
                handlers=[
                    logging.FileHandler(f"{log_dir}/tarenv{args.test_envs[0]}.log"),  # 将日志写入文件
                    logging.StreamHandler()  # 同时输出到控制台
                ]
            )

            logger.info('HParams:')
            for k, v in sorted(hparams.items()):
                print(f'\t{k}: {v}')
            logger.info('Args:')
            for k, v in sorted(vars(args).items()):
                logger.info(f'\t{k}: {v}')

            # import pdb; pdb.set_trace()
            if False and os.listdir(final_csv_dir):
                combined_acc_list = misc.merge_allcsv_files(final_csv_dir, f"test{test}", args.max_epoch, args.epoch_patience, args)
            else :
                combined_acc_list = []

            # import pdb; pdb.set_trace()
            all_files = os.listdir(final_csv_dir)
            combined_files = [f for f in all_files if f.endswith("combined.csv")]
            # import pdb; pdb.set_trace()   
            if len(combined_files) != 0:
                combined_file = combined_files[-1]
                combined_file_path = f"{final_csv_dir}/{combined_file}"
                # if misc.check_done_marker(combined_file_path):
                #     logger.info(f"Test point {test} has been tested, skip")
                #     continue
            
            # 可以开始实验
            temp_result_file = misc.get_next_filename(f"test{test}", final_csv_dir, extension=".csv")
            temp_result_path = f'{final_csv_dir}/{temp_result_file}'

            algorithm_class = algorithms.get_algorithm_class(args.algorithm)
            all_algorithms = [algorithm_class(dataset_input_shape, dataset_num_classes, None, hparams) for i in range(len(src_envs)+1)]
            
            # import pdb; pdb.set_trace()
            if test != "all" and test != "none":
                args.dataset_type = "computem"
                logger.info(f"Start to parse arguments:{args}")
                src_perclass = args.src_perclass
                # import pdb; pdb.set_trace()
                src_dataset = vars(datasets)[args.dataset](root=args.data_dir, test_envs=args.test_envs[0], 
                hparams=hparams, src_perclass=src_perclass, target_perclass=None, logger=logger, args=args,
                add_env_nums_list=None, test=None,is_src=True)

                logger.info(f'prepare src dataset to do test: {test}')
                # import pdb; pdb.set_trace()
                # 此时还未加入目标任务数据，后续extend加入
                in_splits_num = [len(split) for split in src_dataset.train_datasets]
                # import pdb; pdb.set_trace()
                logger.info('computem source data loaders created')
                # for tar_perclass in args.target_perclass_list:

                tar_dataset = vars(datasets)[args.dataset](root=args.data_dir, test_envs=args.test_envs[0], 
                hparams=hparams, src_perclass=None, target_perclass=tar_pcls, logger=logger, args=args, 
                add_env_nums_list=None, test=None, is_src=False)
                
                logger.info(f'prepare tar dataset to do test: {test}')
                in_splits_num.insert(args.test_envs[0],len(tar_dataset.train_datasets[0]))
                for i in range(len(src_envs)):
                    logger.info(f"Env src {src_envs[i]} has {in_splits_num[src_envs[i]]} samples")
                # in_splits_num.insert(args.test_envs[0],len(tar_dataset.train_datasets[0]))
                train_loaders_list_tar, eval_loaders_list_tar = misc.only_get_loaders(tar_dataset, hparams, args)
                train_loader_tar = train_loaders_list_tar[0]
                logger.info(f"Env tar {args.test_envs[0]} has {len(train_loader_tar)} batches")
                eval_loader_tar = eval_loaders_list_tar[0]
                hparams_ = copy.copy(hparams)
                hparams_['batch_size'] = 32
                train_loaders_list_tar_, eval_loaders_list_tar_ = misc.only_get_loaders(tar_dataset, hparams_, args)
                train_loader_tar_g = train_loaders_list_tar_[0]

                # import pdb; pdb.set_trace()
                # 此时还未加入目标任务数据，后续extend加入
                # 目标test领域才有uda数据（有三个），其他只有两个

            ########################hgb hack########################
            eval_loader_names = 'tar_real_env{}_out'.format(args.test_envs[0])
            algorithm = all_algorithms[args.test_envs[0]].to(device)

            # ready_ckp = misc.from_csv_get_checkpoint(final_ckp_dir, checkpoint_type="latest")
            # if ready_ckp is None:
            #     epoch = 0
            #     logger.info(f"Start from scratch")
            # else:
            #     algorithm.load_state_dict(ready_ckp['algorithm_state_dict'])
            #     epoch = ready_ckp['epoch']+ 1 # 从下一个epoch开始
            #     logger.info(f"Loaded checkpoint from {temp_result_path} at epoch {epoch}")
            epoch = 0
            # algorithm.load_state_dict(torch.load("/root/autodl-tmp/train_output/ckp_file/train_hgb_scratch_dynamic_formu_vit_fea_3test_oandm_cc/seedv0_test_envsv[0]_src_perclassv10000_lamdav1.0_batch_sizev850_vit_typevvit_s16/target_perclass_10/testm/checkpoint_245.pth",weights_only=False)['algorithm_state_dict'])
            # epoch = 20

            checkpoint_vals = collections.defaultdict(lambda: []) 
                # import pdb; pdb.set_trace()

            logger.info('Training started')
            with open(temp_result_path, mode='a', newline='') as file:
                writer = csv.writer(file)
                loss_name = [f"tr_loss_v{args.test_envs[0]}"]
                acc_name = [f"tr_acc_v{args.test_envs[0]}"]
                alpha_name = [f"alpha_v{i}" for i in src_envs]
                m_name = [f"m_v{i}" for i in range(len(src_envs)+1)]
                distances_name_list = [f"cosi_sv{i}_2tv" for i in src_envs]
                distances_name_list += [f"manha_sv{i}_2tv" for i in src_envs]
                distances_name_list += [f"ceby_sv{i}_2tv" for i in src_envs]
                distances_name_list += [f"bray_sv{i}_2tv" for i in src_envs]
                distances_name_list += [f"eucli_sv{i}_2tv" for i in src_envs]

                distances_name_list += [f"sv{i}-tr_meanp" for i in src_envs]
                distances_name_list += [f"sv{i}-tr_stdp" for i in src_envs]
                distances_name_list += [f"sv{i}-tr_pow2meanp" for i in src_envs]
                distances_name_list += [f"sv{i}-tr_pow2stdp" for i in src_envs]
                distances_name_list += [f"diffs_sumall"]

                if test != "all" and test != "none":   
                    writer.writerow(["Epoch","real_alltra_nums","M_optimal"]+ alpha_name + m_name + ["min_trace_term"]\
                                        + distances_name_list + loss_name + acc_name)
                    file.flush()    

                else:
                    writer.writerow(["Epoch","real_alltra_nums"]+ loss_name + acc_name)
                    file.flush()

                logger.info(f"loader batch size: {hparams['batch_size']}")
                
                # if test == "all" or test == "none":
                if True:
                        env_add_nums_list = None
                        args.dataset_type = "testm"
                        logger.info(f"Test point {test}")
                        src_perclass = args.src_perclass

                        combined_tar_dataset = vars(datasets)[args.dataset](root=args.data_dir, test_envs=args.test_envs[0], 
                        hparams=hparams, src_perclass=src_perclass, target_perclass=tar_pcls, logger=logger, args=args, 
                        add_env_nums_list=env_add_nums_list, test="all", is_src=False)

                        logger.info(f'prepare combined dataset to do test: {test}')
                        final_train_all_samples_num = combined_tar_dataset.final_train_all_samples_num
                        env_add_nums_list = combined_tar_dataset.add_env_nums_list
                        combined_in_splits_num = len(combined_tar_dataset.train_datasets[0])
                        train_loaders_list, eval_loaders_list = misc.only_get_loaders(combined_tar_dataset, hparams, args)
                        train_loader_g = train_loaders_list[0]
                        eval_loader = eval_loaders_list[0]
                
                previous_epoch_train_samples = set()
                previous_epoch_eval_samples = set()
                while True:
                    current_epoch_train_samples = set()

                    if test != "all" and test != "none":
                        if epoch >= args.pre_epoch:
                            # 其他源任务
                            # import pdb;pdb.set_trace()
                            src_epoch_info = pd.read_csv(f"{args.output_dir}/opti_pre_models_vits_900batch_officehome/combined_allofthem.csv") 
                            Acc_srcenv_list = [src_epoch_info[f'Acc_{i}'].values for i in src_envs]
                            max_acc_epoch_list = [np.nanargmax(Acc_srcenv) for Acc_srcenv in Acc_srcenv_list]
                            logger.info(f"Max acc epoch list: {max_acc_epoch_list}")
                            pretrained_model =[
                                f"{args.output_dir}/opti_pre_models_vits_900batch_officehome/env{i}_best_checkpoint.pth" for i in src_envs
                            ]
                            src_loaded_algorithms = []
                            # import pdb; pdb.set_trace()
                            real_used_epoch = []
                            for i in range(len(src_envs)):
                                tmp_loaded_checkpoint = torch.load(pretrained_model[i],weights_only=False)
                                all_algorithms[src_envs[i]].load_state_dict(tmp_loaded_checkpoint['algorithm_state_dict'])
                                real_used_epoch.append(tmp_loaded_checkpoint['epoch'])
                                src_loaded_algorithms.append(all_algorithms[src_envs[i]])
                            logger.info(f"Real used epoch: {real_used_epoch}")
                            src_algorithms_params = [[x.to(device) for x in src_algorithm.parameters()] for src_algorithm in src_loaded_algorithms]
                            algorithms_params = src_algorithms_params

                            # for src_params in src_algorithms_params:
                            #     algorithms_params.append(misc.manual_deepcopy_tensors(src_params))
                            # # 1.先计算m值
                            algorithm_params = [x for x in algorithm.parameters()]
                            # 此处放入的train_minibatched_iterator可能与上述使用的不同！！
                            algorithms_params.insert(args.test_envs[0], algorithm_params)

                            is_targets = [False if i != args.test_envs[0] else True for i in range(len(src_envs)+1)]
                            src_tasks_num = len(src_envs)
                            target_sample_size = in_splits_num[args.test_envs[0]]
                            in_splits_num_real = env_add_nums_list.copy()
                            in_splits_num_real[args.test_envs[0]] = target_sample_size
                            fisher_and_m_result = misc.fisher_and_get_multis_optimal_m_cc(
                                notnone_grads_idx, algorithm, train_loader_tar, is_targets, src_tasks_num, in_splits_num_real, in_splits_num, algorithms_params, target_sample_size, device, logger, args, hparams)
                            print(in_splits_num_real)

                            # 2.再创建数据集和loader
                            opt_l = fisher_and_m_result["l"].tolist()
                            opt_l.insert(args.test_envs[0], 1) # 之前写的0，好像错了……
                            opt_l = torch.tensor(opt_l).to(device)
                            # env_add_nums_list = [math.ceil(val) for val in fisher_and_m_result["optimal_m_multis"]]
                            # 注意用insert会在原地修改！！也会直接修改best_m_list！！所以需要重新给best_m_list赋值！！
                            # env_add_nums_list.insert(args.test_envs[0], 0)

                            # args.dataset_type = "testm"
                            # logger.info(f"Test point {test}")
                            # src_perclass = args.src_perclass
                            
                            # combined_tar_dataset = vars(datasets)[args.dataset](root=args.data_dir, test_envs=args.test_envs[0], 
                            # hparams=hparams, src_perclass=src_perclass, target_perclass=tar_pcls, logger=logger, args=args, 
                            # add_env_nums_list=env_add_nums_list, test=test, is_src=False)
                            
                            # logger.info(f'prepare combined dataset to do test: {test}')
                            # final_train_all_samples_num = combined_tar_dataset.final_train_all_samples_num
                            # env_add_nums_list = combined_tar_dataset.add_env_nums_list

                            # combined_in_splits_num = len(combined_tar_dataset.train_datasets[0])
                            # train_loaders_list, eval_loaders_list = misc.only_get_loaders(combined_tar_dataset, hparams, args)

                            # train_loader = train_loaders_list[0]
                            # eval_loader = eval_loaders_list[0]

                            # opt_l = [1 for _ in range(len(src_envs)+1)]
                            # opt_l = torch.tensor([1.0,0.26,0.32,0.41]).to(device)
                            train_loader = train_loader_g
                            exit()
                        else:
                            opt_l = [0 for _ in range(len(src_envs))]
                            opt_l.insert(args.test_envs[0], 1)
                            # opt_l.insert(args.test_envs[0], 0)
                            opt_l = torch.tensor(opt_l).to(device)
                            train_loader = train_loader_tar_g
                            # opt_l = torch.tensor([1.0,0.26,0.32,0.41]).to(device)
                            # train_loader = train_loader_g
                    print(opt_l)
                    logger.info(f"Combined tar has {combined_in_splits_num} samples")
                    logger.info(f"Combined tar has {len(train_loader)} batches")
                    logger.info(f"Combined tar has {len(eval_loader)} eval batches")

                    # 3.再训练
                    running_loss = []
                    models_acc = []
                    # import pdb; pdb.set_trace()
                    algorithm.to(device)
                    each_algorithm_loss = 0.0
                    # import pdb; pdb.set_trace()
                    logger.info(f"Start to train tar_pcls:{tar_pcls} test:{test} combined tar epoch: {epoch}")
                    for j, (x, t) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Combined tar env:{args.test_envs[0]} Epoch:{epoch}"):
                        if type(t) == list:
                            y, z = t
                        else:
                            y = t
                            z = torch.tensor([args.test_envs[0]]*x.shape[0])

                        batch_start_time = time.time()
                        minibatches = [(x.to(device), y.to(device), z.to(device))]

                        for image in x:
                            current_epoch_train_samples.add(misc.get_image_hash(image))

                        update_start_time = time.time()
                        # import pdb; pdb.set_trace()
                        # batch_vals = algorithm.update(minibatches,torch.tensor([0.99,0.99,0.99,0.99,0.99,0.99]).to(device))
                        # batch_vals = algorithm.update(minibatches,torch.tensor([0.0, 0.9914, 0.9925, 0.9927, 0.9905, 0.9888]).to(device))
                        if test == "all":
                            batch_vals = algorithm.update(minibatches,torch.tensor([1,1,1,1,1,1]).to(device))
                        else:
                            batch_vals = algorithm.update(minibatches, opt_l)
                        each_algorithm_loss += batch_vals['loss']
                        # logger.info(f"Step {j} after update took {time.time() -update_start_time:.2f}s")
                        checkpoint_vals['batch_time'].append(time.time() - batch_start_time)
                        # loss和penalty
                        for key, val in batch_vals.items():
                            checkpoint_vals[key].append(val)


                    current_epoch_image_count = len(current_epoch_train_samples)
                    logger.info(f"Train Epoch {epoch}: 使用的图片数量为 {current_epoch_image_count}")
                    # 比较当前 epoch 和前一个 epoch 的图片哈希值
                    if previous_epoch_train_samples:
                        # import pdb; pdb.set_trace()
                        common_images = previous_epoch_train_samples.intersection(current_epoch_train_samples)
                        common_image_count = len(common_images)
                        logger.info(f"Tarin Epoch {epoch}: 与前一个 epoch 相同的图片数量为 {common_image_count}")
                    
                    previous_epoch_train_samples = current_epoch_train_samples


                    each_algorithm_loss /= len(train_loader)
                    running_loss.append(each_algorithm_loss)
                    results = {
                        'epoch': epoch,
                    }
                    for key, val in checkpoint_vals.items():
                        # 把输出改成了平均值
                        results[key] = np.mean(val)

                    each_acc_start_time = time.time()

                    if epoch % args.ckp_frequency == 0 :
                        acc, current_epoch_eval_samples = misc.accuracy(algorithm, eval_loader, device)
                        print(acc)
                        # logger.info(f"Eval Epoch {epoch}: 使用的图片数量为 {len(current_epoch_eval_samples)}")
                        # if previous_epoch_eval_samples:
                        #     common_images = previous_epoch_eval_samples.intersection(current_epoch_eval_samples)
                        #     common_image_count = len(common_images)
                        #     logger.info(f"Eval Epoch {epoch}: 与前一个 epoch 相同的图片数量为 {common_image_count}")
                        # previous_epoch_eval_samples = current_epoch_eval_samples

                        # # acc = 0.1
                        # combined_acc_list.append(acc)
                        # models_acc.append(acc)
                        # print(f"Combined tar val took {time.time() - each_acc_start_time:.2f}s")
                        # results[ eval_loader_names+'_acc'] = acc
                    
                        # # 已经分配了多少！！
                        # results['mem_gb'] = torch.cuda.max_memory_allocated() / (1024.*1024.*1024.)
                        # results_keys = sorted(results.keys())
                        # last_results_keys=None
                        # # 先包含了行头！！
                        # if results_keys != last_results_keys:
                        #     misc.print_row(results_keys, colwidth=12)
                        #     last_results_keys = results_keys
                        # misc.print_row([results[key] for key in results_keys],
                        #     colwidth=12)
                        # results.update({
                        #     'hparams': hparams,
                        #     'args': vars(args)
                        # })

                        # formatted_loss = [f"{float(val)}" for val in running_loss]
                        # formatted_acc = [f"{float(val):.4f}" for val in models_acc]
                        # formatted_all_train_samples_size = [int(final_train_all_samples_num)]
                        # if test != "all" and test != "none":
                        #     # 绘画csv表格
                        #     # formatted_m = [round(sum(env_add_nums_list))]
                        #     # formatted_alpha = [f"{float(val):.4f}" for val in fisher_and_m_result["min_distribution_of_alpha"]]
                        #     # formatted_optimal_m_multis = [f"{math.ceil(val)}" for val in env_add_nums_list]
                        #     # formatted_trace_term = [f"{float(val):.4f}" for val in fisher_and_m_result["min_trace_term"]]
                        #     # formatted_all_distances = [f"{float(val)}" for val in fisher_and_m_result["distances_list"]]

                        #     # write_list = [epoch] + formatted_all_train_samples_size + formatted_m + formatted_alpha + formatted_optimal_m_multis + formatted_trace_term\
                        #     #                 +formatted_all_distances + formatted_loss + formatted_acc   
                        #     write_list = [epoch]+formatted_all_train_samples_size+formatted_loss+formatted_acc 
                        # else :
                        #     write_list = [epoch]+formatted_all_train_samples_size+formatted_loss+formatted_acc 
                        acc=0
                        algorithm_state = algorithm.state_dict()
                        misc.save_checkpoint(args.test_envs[0],final_ckp_dir, epoch, algorithm_state, each_algorithm_loss, acc, args)
                        # writer.writerow(write_list)
                        # file.flush()  

                    epoch += 1
                    # import pdb; pdb.set_trace()
                    if epoch > args.pre_epoch + args.epoch_patience and  misc.check_epoch(combined_acc_list, patience=args.epoch_patience, all_epoch_threshold=args.max_epoch):
                        break
                writer.writerow(["done"])
                file.flush()      
                _= misc.merge_allcsv_files(final_csv_dir, f"test{test}", None, None, args)     
        
        # 一个点实验结束可以把该点的concat起来！！combined结果
        final_list = []
        # import pdb; pdb.set_trace()
        max_row = -1
        for test in args.otherpoint_list:
            if test == "all" :
                final_csv_dir = f"{output_dir}/table_file/{a_filtered_args}/{circle_param}/test{test}"
            elif test == "none":
                final_csv_dir = f"{output_dir}/table_file/{n_filtered_args}/{circle_param}/test{test}"
            else:
                final_csv_dir = f"{output_dir}/table_file/{code_name}/{m_filtered_args}/{circle_param}/test{test}"

            # 查找所有的 combined CSV 文件
            # import pdb; pdb.set_trace()
            combined_files = [os.path.join(final_csv_dir,f) for f in os.listdir(final_csv_dir) if f.endswith( "_combined.csv")]
            if not combined_files:
                continue

            # 找到最新的 combined 文件
            latest_combined_file = max(combined_files, key=os.path.getctime)
            print(f"read file: {latest_combined_file}")

            # 读取 CSV 文件
            data = pd.read_csv(latest_combined_file, header=None)
            data = data[:-1]  # 去掉最后一行

            # 取出最后一列
            max_row = max(max_row, data.shape[0]-1)
            acc_column = data.iloc[1:, -1]
            tmp_acc_with_name = pd.concat([pd.Series([f"test{test}"]), acc_column], axis=0).reset_index(drop=True)
            final_list.append(tmp_acc_with_name)
        combined_data = pd.concat([pd.Series(["Epoch"]), pd.Series(range(max_row))], axis=0)
        combined_data.reset_index(drop=True, inplace=True)
        for acc_with_name in final_list:
            combined_data = pd.concat([combined_data, acc_with_name], axis=1, ignore_index=True)

        # 保存最终表格到第一个 test 类型的目录下
        first_test_dir = f"{output_dir}/table_file/{code_name}/{m_filtered_args}/{circle_param}/testm"
        combined_data.to_csv(f'{first_test_dir}/combined_allofthem.csv', index=False, header=False)

