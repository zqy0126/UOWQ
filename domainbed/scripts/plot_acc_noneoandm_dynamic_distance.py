import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import datetime
import os
import glob
import numpy as np


import csv
import os
def check_done_marker(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            reader = csv.reader(file)
            last_row = None
            for row in reader:
                last_row = row
            if last_row and last_row[0] == "done":
                return True
            return False
    else:
        return False    

current_time = datetime.datetime.now()
time_str = current_time.strftime("%Y%m%d_%H%M%S")
picture_name = f"picture_{time_str}"
save_dir = "/data/tmpuser/gitproject/domainbed/output_images"   

import matplotlib.pyplot as plt
def plot_distance_metrics(computem_csv, test_envs, pcls, src_envs):
    # 提取数据
    distance_cosi_list = [computem_csv[f"cosi_sv{i}_2tv"] for i in range(6) if i != test_envs]
    distance_manha_list = [computem_csv[f"manha_sv{i}_2tv"] for i in range(6) if i != test_envs]
    distance_ceby_list = [computem_csv[f"ceby_sv{i}_2tv"] for i in range(6) if i != test_envs]
    distance_bray_list = [computem_csv[f"bray_sv{i}_2tv"] for i in range(6) if i != test_envs]
    distance_eucli_list = [computem_csv[f"eucli_sv{i}_2tv"] for i in range(6) if i != test_envs]

    distance_meanp_list = [computem_csv[f"sv{i}-tr_meanp"] for i in range(6) if i != test_envs]
    distance_stdp_list = [computem_csv[f"sv{i}-tr_stdp"] for i in range(6) if i != test_envs]
    distance_pow2meanp_list = [computem_csv[f"sv{i}-tr_pow2meanp"] for i in range(6) if i != test_envs]
    distance_pow2stdp_list = [computem_csv[f"sv{i}-tr_pow2stdp"] for i in range(6) if i != test_envs]
    distance_diffs_sumall = computem_csv[f"diffs_sumall"]

    # 创建图形并绘制 Cosine Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_cosi_list):
        plt.plot(distance_list, label=f'Cosine Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Cosine Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Cosine_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Manhattan Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_manha_list):
        plt.plot(distance_list, label=f'Manhattan Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Manhattan Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Manhattan_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Cebychev Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_ceby_list):
        plt.plot(distance_list, label=f'Cebychev Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Cebychev Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Cebychev_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Bray-Curtis Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_bray_list):
        plt.plot(distance_list, label=f'Bray-Curtis Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Bray-Curtis Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Bray-Curtis_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Euclidean Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_eucli_list):
        plt.plot(distance_list, label=f'Euclidean Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Euclidean Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Euclidean_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Mean Power Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_meanp_list):
        plt.plot(distance_list, label=f'Mean Power Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Mean Power Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Mean_Power_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Standard Deviation Power Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_stdp_list):
        plt.plot(distance_list, label=f'Standard Deviation Power Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Standard Deviation Power Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Standard_Deviation_Power_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Power 2 Mean Power Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_pow2meanp_list):
        plt.plot(distance_list, label=f'Power 2 Mean Power Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Power 2 Mean Power Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Power_2_Mean_Power_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Power 2 Standard Deviation Power Distance
    plt.figure(figsize=(10, 6))
    for i, distance_list in enumerate(distance_pow2stdp_list):
        plt.plot(distance_list, label=f'Power 2 Standard Deviation Power Distance env{src_envs[i]}')
    plt.legend()
    plt.title('Power 2 Standard Deviation Power Distance Metrics')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Power_2_Standard_Deviation_Power_Distance_Metrics_{pcls}")
    plt.show()
    plt.close()

    # 创建图形并绘制 Sum of All Differences
    plt.figure(figsize=(10, 6))
    plt.plot(distance_diffs_sumall)
    plt.title('Sum of All Differences')
    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/Sum_of_All_Differences_{pcls}")
    plt.show()
    plt.close()


fisher_dir = f"/data/tmpuser/gitproject/domainbed_output/train_hgb_scratch_dynamic_3test_oandm/tarenv3_trainbc320_uptoep30_sd0"

fisher_dir_list = sorted(os.listdir(fisher_dir), key=lambda x: int(x.split('_')[-1]))

test_envs=3
src_envs = [i for i in range(6) if i != test_envs]
fisher_final_list = []
# 遍历指定目录下的所有子目录
for dir in fisher_dir_list:
    # 查找所有的 CSV 文件
    pcls = dir.split("_")[-1]
    if int(dir.split('_')[-1]) >= 0:
        csv_files = glob.glob(os.path.join(fisher_dir, dir,"*.csv"))
        for csv_file in csv_files:
            if check_done_marker(csv_file) and csv_file.split("/")[-1].startswith("test_11_28"):
                # 读取 CSV 文件
                # final_temp_list = [dir]
                # 将读取的数s据添加到 all_data 中
                # selected_epoch = list(range(0,30))
                # import pdb; pdb.set_trace()
                computem_csv = pd.read_csv(csv_file)
                computem_csv = computem_csv[:-1]
    
                plot_distance_metrics(computem_csv, test_envs, pcls, src_envs)
