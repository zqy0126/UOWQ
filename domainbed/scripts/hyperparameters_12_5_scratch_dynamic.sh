#!/bin/bash
! nvcc --version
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
    jq --arg key "$key" --argjson value "$value" '.[$key] = $value' "$file_path" > tmp.$$.json && mv tmp.$$.json "$file_path"
}
cd /data/tmpuser/gitproject/domainbed
# cd /data/tmpuser/gitproject/domainbed
# 循环遍历种子和epoch
echo "Current working directory: $(pwd)"

    # 如改动相应的代码模块，才改动result_name它的变动会导致all的测试重算（所以记录的是代码版本）
    # 一个空格都不能有！！！注意后面那个是里边""外边''
    # full_epoch=30 tar_pcls="[5,10,15,20,25,30,35,40]" src_pcls=1000
    # full_epoch=30 tar_pcls="[45,50,60,80,100,120,150]" src_pcls=1000
    # full_epoch=30 tar_pcls="[170,200,230,250,270,300]" src_pcls=1000
    # full_epoch=30 tar_pcls="[5,10,300]" src_pcls=1000
    full_epoch=30 tar_pcls="[200,80,100]" src_pcls=1000
    # full_epoch=30 tar_pcls="[50,150,180]" src_pcls=1000
    # full_epoch=30 tar_pcls="[120,250,30]" src_pcls=1000
    # full_epoch=2 tar_pcls="[10]" src_pcls=1000

    # test_envs=1因为测试了1环境的正确率最低！具有代表性
    test_envs=3 nworkers=8 otherpoint_list='["all","m"]' result_name="test_11_28"
    holdout_fraction=0.2 batch_size=320
    # holdout_fraction=0.2 batch_size=256
    data_path="/data/tmpuser/dataset/"
    # 如果重新开一个实验且换了batchsize则需要重跑1pre_srcmodels
    script_presrc="domainbed.scripts.train_hgb_1pre_srcmodels"
    script_computem="domainbed.scripts.train_hgb_scratch_dynamic_2fisher_nopre"
    script_testm="domainbed.scripts.train_hgb_scratch_dynamic_3test_oandm"

    # 以下是hparams的设置（除了重要的batchsize已提出）
    data_augmentation=false resnet18=true resnet50_augmix=false
    dinov2=false vit=false vit_attn_tune=false freeze_bn=false
    lars=false linear_steps=500 resnet_dropout=0.0 vit_dropout=0.0
    nonlinear_classifier=false
    hparams="$(pwd)/domainbed/hgb_exam_json/test1_tete.json"

    params=(
        "data_augmentation" "${data_augmentation}" "resnet18" "${resnet18}" "resnet50_augmix" "${resnet50_augmix}"
        "dinov2" "${dinov2}" "vit" "${vit}" "vit_attn_tune" "${vit_attn_tune}" "freeze_bn" "${freeze_bn}"
        "lars" "${lars}" "linear_steps" "${linear_steps}" "resnet_dropout" "${resnet_dropout}" "vit_dropout" "${vit_dropout}"
        "nonlinear_classifier" "${nonlinear_classifier}" "batch_size" "${batch_size}"
    )
    for ((i=0; i<${#params[@]}; i+=2)); do
        uj "${hparams}" "${params[i]}" "${params[i+1]}"
    done
    # echo "doing pre src models training..."
    # python3 -m  "${script_presrc}" \
    # --full_epoch 30 --test_envs "${test_envs}" --nworkers "${nworkers}" --dataset_type computem \
    # --result_name "${result_name}" --src_perclass 1000 --data_dir "${data_path}" \
    # --dataset DomainNet --algorithm Computheta --hparams "${hparams}" \
    # --hparams_seed 0 --trial_seed 0 --seed 0 --output_dir train_output --holdout_fraction "${holdout_fraction}" \
    # --coding_dirname "$(pwd)/../domainbed_output" \

    echo "doing fisher nopre ..."
    python3 -m  "${script_computem}" \
    --full_epoch "${full_epoch}" --test_envs "${test_envs}" --nworkers "${nworkers}" --dataset_type computem \
    --result_name "${result_name}" --target_perclass_list "${tar_pcls}" --src_perclass "${src_pcls}" \
    --presrc_path "${script_presrc}" --data_dir "${data_path}" --dataset DomainNet --algorithm Computheta \
    --hparams "${hparams}" --hparams_seed 0 --trial_seed 0 --seed 0 --output_dir train_output --holdout_fraction "${holdout_fraction}" \
    --coding_dirname "$(pwd)/../domainbed_output" \

    echo "doing test m and other points..."
    python3 -m "${script_testm}" \
    --full_epoch "${full_epoch}" --test_envs "${test_envs}" --nworkers "${nworkers}" --otherpoint_list "${otherpoint_list}" --dataset_type testm \
    --result_name "${result_name}" --target_perclass_list "${tar_pcls}" --src_perclass "${src_pcls}" \
    --data_dir "${data_path}" --dataset DomainNet --algorithm Computheta --hparams "${hparams}" \
    --hparams_seed 0 --trial_seed 0 --seed 0 --output_dir train_output --holdout_fraction "${holdout_fraction}"\
    --computem_path "${script_computem}" --presrc_path "${script_presrc}" --coding_dirname "$(pwd)/../domainbed_output" \

    # 记录时间
    time_end=$(date +%s)
    time_consuming=$((time_end - time_start))
    echo "Time consuming: ${time_consuming} seconds"