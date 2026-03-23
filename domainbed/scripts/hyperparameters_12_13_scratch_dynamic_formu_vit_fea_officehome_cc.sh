#!/bin/bash
#SBATCH -J 12_13_scratch_dynamic_formu_vit_fea_cc
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -N 1

# export CUDA_VISIBLE_DEVICES=3
# HF_ENDPOINT=https://hf-mirror.com

nvcc --version
# 开始时间
time_start=$(date +%s)

# 更新 YAML 文件的函数
# update_yaml() {
#     local file_path=$1
#     local key=$2
#     local value=$3
#     sed -i "s/\(${key}:\s*\).*\$/\1${value}/" "${file_path}"
# }

uj() {
    local file_path=$1
    local key=$2
    local value=$3
    local temp_file=$(mktemp)
    awk -v k="$key" -v v="$value" '
    BEGIN { 
        found = 0 
    }
    {
        if ($0 ~ "\"" k "\"") {
            if (v ~ /^".*"$/ || v ~ /^(true|false|[0-9]+(\.[0-9]+)?)$/) {
                sub(/: [^,]+/, ": " v)
            } else {
                sub(/: [^,]+/, ": \"" v "\"")
            }
            found = 1
        }
        print
    }
    END {
        if (!found) {
            if (v ~ /^".*"$/ || v ~ /^(true|false|[0-9]+(\.[0-9]+)?)$/) {
                print "\"" k "\": " v
            } else {
                print "\"" k "\": \"" v "\""
            }
        }
    }' "$file_path" > "$temp_file" && mv "$temp_file" "$file_path"
}


# cd /home/guanbohuang/transfer_fisher_new_12_11/transfer_fisher_for_src_num
# cd /data/tmpuser/gitproject/domainbed
# 循环遍历种子和epoch
echo "Current working directory: $(pwd)"
for test_envs in {0..3}
do
    # 如改动相应的代码模块，才改动result_name它的变动会导致all的测试重算（所以记录的是代码版本）
    # 一个空格都不能有！！！注意后面那个是里边""外边''
    # tar_pcls="[5,10,300]" src_pcls=1000000
    # tar_pcls="[200,80,100]" src_pcls=1000000
    # tar_pcls="[50,150,180,120,250,30]" src_pcls=10000
    # tar_pcls="[5,10,300,200,80,100]" src_pcls=10000

    # 12_15在跑
    # tar_pcls="[5,150,50,20,60,80]" src_pcls=10000
    # tar_pcls="[10,40,120,15,30,100]" src_pcls=10000
    # tar_pcls="[5,40,20]" src_pcls=10000
    # tar_pcls="[10,15,30]" src_pcls=10000
    tar_pcls="[10]" src_pcls=10000
    # tar_pcls="[30]" src_pcls=10000
    # tar_pcls="[15]" src_pcls=10000
    # tar_pcls="[30,40]" src_pcls=10000

    # tar_pcls="[120,250,30]" src_pcls=1000000
    # test_envs=1因为测试了1环境的正确率最低！具有代表性
    lamda=1
    # test_envs=3 nworkers=8 otherpoint_list='["m"]' vit_type=""vit_s16"" res_type=""None""
    nworkers=8 otherpoint_list='["m"]' vit_type=""vit_s16"" res_type=""None""
    # test_envs=5 nworkers=8 otherpoint_list='["m"]'  
    # vit参数用于给none情况多添一个路径！,max_epoch是从0开始算的！！指的epoch序号！！
    holdout_fraction=0.2 batch_size=900 ckp_freq=1 max_epoch=60 epoch_patience=10
    src_ratio_list='[1,1,1,1]'
    # src_ratio_list='[0.5,0.5,0.5,0.5]'
    # holdout_fraction=0.2 batch_size=256
    # data_path="/home/guanbohuang/dataset"
    # data_path="/work/tmpuser/dataset"
    # data_path="/data/tmpuser/dataset"
    data_path="/root/autodl-tmp/dataset"
    train_output="/root/autodl-tmp/train_output"
    # 如果重新开一个实验且换了batchsize则需要重跑1pre_srcmodels
    script_presrc="domainbed.scripts.train_hgb_scratch_dynamic_formu_vit_fea_1pre_srcmodels"
    script_testm="domainbed.scripts.train_hgb_scratch_dynamic_formu_vit_fea_3test_oandm_officehome_cc"

    # 以下是重要的参数设置,用于命名和分类路径！！
    impor_args_m='["test_envs","batch_size","src_perclass","vit_type","seed","lamda"]' 
    impor_args_a='["test_envs","batch_size","src_perclass","vit_type","seed"]' 
    impor_args_n='["test_envs","batch_size","vit_type","seed"]'

    # 以下是hparams的设置（除了重要的batchsize已提出）
    data_augmentation=false resnet18=false resnet50_augmix=false
    dinov2=false vit_attn_tune=false freeze_bn=false
    lars=false linear_steps=500 resnet_dropout=0.0 vit_dropout=0.0
    nonlinear_classifier=false vit=true res=false
    hparams="$(pwd)/domainbed/hgb_exam_json/test1_vits.json"

    params=(
        "data_augmentation" "${data_augmentation}" "resnet18" "${resnet18}" "resnet50_augmix" "${resnet50_augmix}"
        "dinov2" "${dinov2}" "vit" "${vit}" "res" "${res}" "vit_attn_tune" "${vit_attn_tune}" "freeze_bn" "${freeze_bn}"
        "lars" "${lars}" "linear_steps" "${linear_steps}" "resnet_dropout" "${resnet_dropout}" "vit_dropout" "${vit_dropout}"
        "nonlinear_classifier" "${nonlinear_classifier}" "batch_size" "${batch_size}"
        "vit_type" "${vit_type}"  "res_type" "${res_type}"
    )
    for ((i=0; i<${#params[@]}; i+=2)); do
        uj "${hparams}" "${params[i]}" "${params[i+1]}"
    done

    # echo "doing pre src models training..."
    # python3 -m  "${script_presrc}" \
    # --nworkers "${nworkers}" --dataset_type computem --impor_args_n "${impor_args_n}" \
    # --all_perclass 10000 --data_dir "${data_path}" --vit_type "${vit_type}" --res_type "${res_type}"\
    # --dataset DomainNet --algorithm Computheta --hparams "${hparams}" --batch_size "${batch_size}"\
    # --hparams_seed 0 --trial_seed 0 --seed 0 --output_dir train_output --holdout_fraction "${holdout_fraction}" \
    # --max_epoch "${max_epoch}" --ckp_frequency "${ckp_freq}" --epoch_patience "${epoch_patience}" \

    echo "doing test m and other points..."
    python3 -m "${script_testm}" \
    --test_envs "${test_envs}" --nworkers "${nworkers}" --otherpoint_list "${otherpoint_list}" --dataset_type testm \
    --target_perclass_list "${tar_pcls}" --src_perclass "${src_pcls}" --batch_size "${batch_size}"\
    --data_dir "${data_path}" --dataset OfficeHome --algorithm Computheta --hparams "${hparams}" --vit_type "${vit_type}"\
    --hparams_seed 0 --trial_seed 0 --seed 0 --output_dir "${train_output}" --holdout_fraction "${holdout_fraction}"\
    --src_ratio_list "${src_ratio_list}"\
    --presrc_path "${script_presrc}" --impor_args_m "${impor_args_m}" --impor_args_a "${impor_args_a}" --impor_args_n "${impor_args_n}"\
    --ckp_frequency "${ckp_freq}" --max_epoch "${max_epoch}" --epoch_patience "${epoch_patience}" --lamda "${lamda}"\

    # 记录时间
    time_end=$(date +%s)
    time_consuming=$((time_end - time_start))
    echo "Time consuming: ${time_consuming} seconds"
done
