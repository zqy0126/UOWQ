import csv
import os
import pandas as pd
import numpy as np

all_models_dir = "/data/tmpuser/gitproject/domainbed/domainbed/scripts/train_hgb_1pre_srcmodels/tarenv1_trainbc320_uptoep30_sd0_srcbc1000/all_models_pre_srcmodels.csv"
extend_models_dir = "/data/tmpuser/gitproject/domainbed/domainbed/scripts/train_hgb_1pre_srcmodels/tarenv1_trainbc320_uptoep30_sd0_srcbc1000/chuchang_test_11_28_pre_srcmodels.csv"
new_all_models_dir = "/data/tmpuser/gitproject/domainbed/domainbed/scripts/train_hgb_1pre_srcmodels/tarenv1_trainbc320_uptoep30_sd0_srcbc1000/new_all_models_pre_srcmodels.csv"
all_models = pd.read_csv(all_models_dir,header=None, index_col=None)
extend_models = pd.read_csv(extend_models_dir,header=None, index_col=None)
# import pdb; pdb.set_trace()
env1_loss = extend_models[2]
env1_acc = extend_models[7]

all_models.insert(2, 'env1_loss', env1_loss)
all_models.insert(8, 'env1_acc', env1_acc)

all_models.to_csv(new_all_models_dir,header=None,index=None)