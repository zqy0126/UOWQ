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
save_dir = "/data/tmpuser/gitproject/domainbed/output_images/domain5"
os.makedirs(save_dir, exist_ok=True)

fisher_dir = f"/data/tmpuser/gitproject/domainbed/train_output/table_file/train_hgb_scratch_dynamic_formu_3test_oandm/seedv0_test_envsv[5]_src_perclassv1000_batch_sizev320"

fisher_dir_list = sorted(os.listdir(fisher_dir), key=lambda x: int(x.split('_')[-1]))

test_envs=5
fisher_final_list = []
# 遍历指定目录下的所有子目录
for dir in fisher_dir_list:
    # 查找所有的 CSV 文件
    if int(dir.split('_')[-1]) >= 0:
        csv_files = [os.path.join(fisher_dir, dir,"testm",f) for f in os.listdir(os.path.join(fisher_dir, dir,"testm"))]
        for csv_file in csv_files:
            if check_done_marker(csv_file) and csv_file.split("/")[-1].endswith("combined.csv"):
                # 读取 CSV 文件
                final_temp_list = [dir]
                # 将读取的数据添加到 all_data 中
                # import pdb; pdb.set_trace()
                computem_csv = pd.read_csv(csv_file)
                computem_csv = computem_csv[:-1]

                row_ceiling = computem_csv.shape[0]
                selected_epoch = list(range(0,min(60,row_ceiling)))
    
                m_optimal_list = computem_csv['M_optimal'].values
                src_alpha_list = [computem_csv[f"alpha_v{i}"] for i in range(6) if i != test_envs]
                src_m_list = [computem_csv[f"m_v{i}"] for i in range(6) if i != test_envs]
                acc1_list = computem_csv[f'tr_acc_v{test_envs}'].values[selected_epoch]

                max_acc_index = np.argmax(acc1_list)
                max_acc = acc1_list[max_acc_index]
                m_optimal = m_optimal_list[max_acc_index]
                best_alpha_list = [src_alpha_list[i][max_acc_index] for i in range(len(src_alpha_list))]

                final_temp_list += [m_optimal]
                final_temp_list += best_alpha_list

                fisher_final_list.append(final_temp_list)



data_dir = \
"/data/tmpuser/gitproject/domainbed/train_output/table_file/train_hgb_scratch_dynamic_formu_3test_oandm/seedv0_test_envsv[5]_src_perclassv1000_batch_sizev320"

# 初始化一个空的 DataFrame，用于存储所有读取的数据

dir_list = sorted(os.listdir(data_dir), key=lambda x: int(x.split('_')[-1]))
final_list = []
# 遍历指定目录下的所有子目录
for dir in dir_list:
    # 查找所有的 CSV 文件
    if int(dir.split('_')[-1]) >= 0:
        # import pdb; pdb.set_trace()
        csv_files = [os.path.join(data_dir, dir,"testm",f) for f in os.listdir(os.path.join(data_dir, dir,"testm"))]
        for csv_file in csv_files:
            # import pdb; pdb.set_trace()
            if csv_file.split("/")[-1].startswith("combined"):
                # 读取 CSV 文件
                # import pdb; pdb.set_trace()
                final_temp_list = [dir]
                data = pd.read_csv(csv_file, header=None)
                # 将读取的数据添加到 all_data 中
                row_ceiling = data.shape[0]
                selected_epoch = list(range(0,min(60,row_ceiling)))
                
                testm_col_index = data.iloc[0].str.contains('testm').idxmax()
                # import pdb; pdb.set_trace()
                m_acc_column = pd.to_numeric(data.iloc[selected_epoch,testm_col_index], errors='coerce')
                
                testall_col_index = data.iloc[0].str.contains('testall').idxmax()
                all_acc_column = pd.to_numeric(data.iloc[selected_epoch, testall_col_index], errors='coerce')

                testnone_col_index = data.iloc[0].str.contains('testnone').idxmax()
                none_acc_column = pd.to_numeric(data.iloc[selected_epoch, testnone_col_index], errors='coerce')

                # 找到 acc 列的最大值的索引
                max_m_acc_index = m_acc_column.idxmax()
                max_all_acc_index = all_acc_column.idxmax()
                max_none_acc_index = none_acc_column.idxmax()
                
                # 提取代表值
                final_temp_list += [none_acc_column[max_none_acc_index]]
                final_temp_list += [all_acc_column[max_all_acc_index]]
                final_temp_list += [m_acc_column[max_m_acc_index]]

                final_list.append(final_temp_list)

# 将 numpy 数组转换为 DataFrame
df_final = pd.DataFrame(final_list)
df_fisher_final = pd.DataFrame(fisher_final_list)
# import pdb; pdb.set_trace()
# 根据第一列的值进行合并
merged_df = pd.merge(df_final, df_fisher_final, on=0, how='inner')
# 打印结果

print(merged_df)

m_optimal_name = ['M_optimal']
src_alpha_name = [f"alpha_env{i}" for i in range(6) if i != test_envs]
src_m_name = [f"m_env{i}" for i in range(6) if i != test_envs]

# 进行数据操作，例如保存合并后的数据到新的 CSV 文件
merged_df.columns = ['PCLS'] + ['acc_none', 'acc_all', 'acc_m'] + ['M_optimal'] + src_alpha_name
merged_df.to_csv('computem_all_data.csv', index=False)

picture_name = f"picture_{time_str}"

#####----

# x 轴使用列名，y 轴使用对应的值
loss_x = merged_df.iloc[:,0]

draw_acc_none = merged_df.iloc[:,1]
draw_acc_all = merged_df.iloc[:,2]
draw_acc_m = merged_df.iloc[:,3]
draw_optimal_m = merged_df.iloc[:,4]


loss_x = [int(i.split('_')[-1]) for i in loss_x]

# 绘制图形
fig, axes = plt.subplots(2, 1, figsize=(21, 18), sharex=True)

# # 绘制 loss 子图
# axes[0].plot(loss_x, loss_all, marker='o', label="Loss all", color='blue')
# axes[0].plot(loss_x, loss_m, marker='o', label="Loss m", color='green')
# axes[0].plot(loss_x, loss_none, marker='o', label="Loss none", color='red')
# axes[0].set_title("Loss Over PCLS")
# axes[0].set_ylabel("Loss")
# axes[0].grid()
# axes[0].legend()

# 绘制 acc 子图
axes[0].plot(loss_x, draw_acc_all, marker='o', label="Accuracy all", color='blue')
axes[0].plot(loss_x, draw_acc_m, marker='o', label="Accuracy m", color='green')
axes[0].plot(loss_x, draw_acc_none, marker='o', label="Accuracy none", color='red')
axes[0].set_title("Accuracy Over PCLS")
axes[0].set_xlabel("Target PCLS")
axes[0].set_ylabel("Accuracy")
axes[0].grid()
axes[0].legend()
# import pdb; pdb.set_trace()
axes[1].plot(loss_x, draw_optimal_m, marker='o', label="m optimal", color='blue')
axes[1].set_title("Optimal transfer samples Over PCLS")
axes[1].set_xlabel("Target PCLS")
axes[1].set_ylabel("Accuracy")
axes[1].grid()
axes[1].legend()

# # 添加水平线和垂直线
# thresholds = [60, 65, 70, 75, 80, 85, 90]
# for threshold in thresholds:
#     # 找到 acc 达到 threshold 的第一个位置
#     idx = next((i for i, val in enumerate(acc_m) if val >= threshold), None)
#     if idx is not None:
#         axes[1].axhline(y=threshold, color='gray', linestyle='--', linewidth=0.5)
#         axes[1].axvline(x=loss_x[idx], color='gray', linestyle='--', linewidth=0.5)
#         axes[1].text(loss_x[idx], threshold, f'({loss_x[idx]}, {threshold})', fontsize=20, verticalalignment='bottom')

# 调整 x 轴标签旋转
plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha="right")

# 调整布局
plt.tight_layout()
plt.savefig(f"{save_dir}/{picture_name}")
plt.show()
