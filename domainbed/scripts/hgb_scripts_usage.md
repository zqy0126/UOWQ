
## 运行环境为 
    ./hgb_scripts_requirements.txt
    python == 3.9.10

## 运行主要方法为
    cd /data/tmpuser/gitproject/domainbed (主要cd到第一个domainbed下)
    bash domainbed/scripts/hyperparameters_11_26.sh

## bash命令主要内容：
    主要为3个部分：

    doing pre src models training...
    1. 训练五个源任务模型（跑一次得到对应的源任务的各个epoch的源模型参数即可）
    （代码会存下来每个epoch对应的五个源任务的模型参数，后续算m值时会用到源任务最高accuracy的模型参数）

    doing fisher nopre ...
    2. 单独训目标任务，计算得到fisher值，根据fisher打点算出来m值
    （代码会训目标任务，每个epoch计算一次fisher值和对应的最优m值，其中会存下来目标任务的无迁移时的测试结果）

    doing test m and other points...
    3. 测试目标任务的，在不同迁移量下的结果
    （代码会自己combined最后不同点的测试结果，输出为csv，上述除了模型参数和log，都是存在了csv表里）

    可以单独对每个部分的任务进行设置参数重新训练针对项，但是一般情况下都是使用的统一参数来简化实验。
    参数解释：
    full_epoch(每个任务，不管是在训练还是测试的使用epoch数) 
    tar_pcls（目标任务的每类使用数量，是列表形式，会遍历每个使用数量训完再进下一个代码，注意输入不要有空格） 
    src_pcls（源任务的每类使用数量，不管是目标任务还是源任务都设置了在已有每类数据量和需求每类数据量中取其小的值）
    test_envs=1（目标任务环境）（从0到5中选择一个）
    nworkers=16（dataset的worker数量）
    otherpoint_list（目前只实现了'm'和'all'的测试点）
    result_name（代码版本的名字，建议不要乱改，会导致all重新计算费时间）
    holdout_fraction（将原数据集划分为训练集和测试集时测试集的占比，它越大测试集越大）
    batch_size=128（训练时的batchsize，测试时的batchsize已经写死了）
    script_presrc（训源任务代码名称）
    script_computem（计算m代码名称）
    script_testm（测试m代码名称）
    data_path 直接指到"/data/tmpuser/dataset/"的就可以了（不用再细化），其下可能包含（domain_net、office_home）文件

