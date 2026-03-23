# OSW

准备预训练模型 opti_pre_models_vits_850batch 和 opti_pre_models_vits_900batch_officehome

执行以下命令计算最优 alpha 和 l 组合

```py
bash domainbed/scripts/hyperparameters_12_13_scratch_dynamic_formu_vit_fea_cc.sh
bash domainbed/scripts/hyperparameters_12_13_scratch_dynamic_formu_vit_fea_officehome_cc.sh
```

原始实验结果位于 out.txt

绘图脚本位于 osw_visual_source.py