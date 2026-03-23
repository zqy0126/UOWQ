# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

"""
Things that don't belong anywhere else
"""

import copy
import math
import hashlib
import sys
from collections import OrderedDict
from numbers import Number
import operator

import numpy as np
import torch
from collections import Counter
from itertools import cycle
from tqdm import tqdm


def distance(h1, h2):
    ''' distance of two networks (h1, h2 are classifiers)'''
    dist = 0.
    for param in h1.state_dict():
        h1_param, h2_param = h1.state_dict()[param], h2.state_dict()[param]
        dist += torch.norm(h1_param - h2_param) ** 2  # use Frobenius norms for matrices
    return torch.sqrt(dist)

def proj(delta, adv_h, h):
    ''' return proj_{B(h, \delta)}(adv_h), Euclidean projection to Euclidean ball'''
    ''' adv_h and h are two classifiers'''
    dist = distance(adv_h, h)
    if dist <= delta:
        return adv_h
    else:
        ratio = delta / dist
        for param_h, param_adv_h in zip(h.parameters(), adv_h.parameters()):
            param_adv_h.data = param_h + ratio * (param_adv_h - param_h)
        # print("distance: ", distance(adv_h, h))
        return adv_h

def l2_between_dicts(dict_1, dict_2):
    assert len(dict_1) == len(dict_2)
    dict_1_values = [dict_1[key] for key in sorted(dict_1.keys())]
    dict_2_values = [dict_2[key] for key in sorted(dict_1.keys())]
    return (
        torch.cat(tuple([t.view(-1) for t in dict_1_values])) -
        torch.cat(tuple([t.view(-1) for t in dict_2_values]))
    ).pow(2).mean()

class ErmPlusPlusMovingAvg:
    def __init__(self, network):
        self.network = network
        self.network_sma = copy.deepcopy(network)
        self.network_sma.eval()
        self.sma_start_iter = 600
        self.global_iter = 0
        self.sma_count = 0

    def update_sma(self):
        self.global_iter += 1
        new_dict = {}
        if self.global_iter>=self.sma_start_iter:
            self.sma_count += 1
            for (name,param_q), (_,param_k) in zip(self.network.state_dict().items(), self.network_sma.state_dict().items()):
                if 'num_batches_tracked' not in name:
                   new_dict[name] = ((param_k.data.detach().clone()* self.sma_count + param_q.data.detach().clone())/(1.+self.sma_count))
        else:
            for (name,param_q), (_,param_k) in zip(self.network.state_dict().items(), self.network_sma.state_dict().items()):
                if 'num_batches_tracked' not in name:
                    new_dict[name] = param_q.detach().data.clone()
        self.network_sma.load_state_dict(new_dict)


class MovingAverage:

    def __init__(self, ema, oneminusema_correction=True):
        self.ema = ema
        self.ema_data = {}
        self._updates = 0
        self._oneminusema_correction = oneminusema_correction

    def update(self, dict_data):
        ema_dict_data = {}
        for name, data in dict_data.items():
            data = data.view(1, -1)
            if self._updates == 0:
                previous_data = torch.zeros_like(data)
            else:
                previous_data = self.ema_data[name]

            ema_data = self.ema * previous_data + (1 - self.ema) * data
            if self._oneminusema_correction:
                # correction by 1/(1 - self.ema)
                # so that the gradients amplitude backpropagated in data is independent of self.ema
                ema_dict_data[name] = ema_data / (1 - self.ema)
            else:
                ema_dict_data[name] = ema_data
            self.ema_data[name] = ema_data.clone().detach()

        self._updates += 1
        return ema_dict_data



def make_weights_for_balanced_classes(dataset):
    counts = Counter()
    classes = []
    for _, y in dataset:
        y = int(y)
        counts[y] += 1
        classes.append(y)

    n_classes = len(counts)

    weight_per_class = {}
    for y in counts:
        # 较少出现的类别对损失函数的贡献更大
        weight_per_class[y] = 1 / (counts[y] * n_classes)

    weights = torch.zeros(len(dataset))
    for i, y in enumerate(classes):
        weights[i] = weight_per_class[int(y)]

    # 每个数据样本都有一个权重！！
    return weights

def pdb():
    sys.stdout = sys.__stdout__
    import pdb
    print("Launching PDB, enter 'n' to step to parent function.")
    pdb.set_trace()

def seed_hash(*args):
    """
    Derive an integer hash from all args, for use as a random seed.
    """
    args_str = str(args)
    return int(hashlib.md5(args_str.encode("utf-8")).hexdigest(), 16) % (2**31)

def print_separator():
    print("="*80)

def print_row(row, colwidth=10, latex=False):
    if latex:
        sep = " & "
        end_ = "\\\\"
    else:
        sep = "  "
        end_ = ""

    def format_val(x):
        if np.issubdtype(type(x), np.floating):
            x = "{:.10f}".format(x)
        return str(x).ljust(colwidth)[:colwidth]
    print(sep.join([format_val(x) for x in row]), end_)

class _SplitDataset(torch.utils.data.Dataset):
    """Used by split_dataset"""
    def __init__(self, underlying_dataset, keys):
        super(_SplitDataset, self).__init__()
        self.underlying_dataset = underlying_dataset
        self.keys = keys
    def __getitem__(self, key):
        return self.underlying_dataset[self.keys[key]]
    def __len__(self):
        return len(self.keys)

def split_dataset(dataset, n, seed=0):
    """
    Return a pair of datasets corresponding to a random split of the given
    dataset, with n datapoints in the first dataset and the rest in the last,
    using the given random seed
    """
    assert(n <= len(dataset))
    keys = list(range(len(dataset)))
    np.random.RandomState(seed).shuffle(keys)
    keys_1 = keys[:n]
    keys_2 = keys[n:]
    return _SplitDataset(dataset, keys_1), _SplitDataset(dataset, keys_2)

def random_pairs_of_minibatches(minibatches):
    perm = torch.randperm(len(minibatches)).tolist()
    pairs = []

    for i in range(len(minibatches)):
        j = i + 1 if i < (len(minibatches) - 1) else 0

        xi, yi = minibatches[perm[i]][0], minibatches[perm[i]][1]
        xj, yj = minibatches[perm[j]][0], minibatches[perm[j]][1]

        min_n = min(len(xi), len(xj))

        pairs.append(((xi[:min_n], yi[:min_n]), (xj[:min_n], yj[:min_n])))

    return pairs

def split_meta_train_test(minibatches, num_meta_test=1):
    n_domains = len(minibatches)
    perm = torch.randperm(n_domains).tolist()
    pairs = []
    meta_train = perm[:(n_domains-num_meta_test)]
    meta_test = perm[-num_meta_test:]

    for i,j in zip(meta_train, cycle(meta_test)):
         xi, yi = minibatches[i][0], minibatches[i][1]
         xj, yj = minibatches[j][0], minibatches[j][1]

         min_n = min(len(xi), len(xj))
         pairs.append(((xi[:min_n], yi[:min_n]), (xj[:min_n], yj[:min_n])))

    return pairs

def accuracy(network, loader, device):
    current_epoch_eval_samples = set()
    correct = 0
    total = 0

    # 整个网络全部eval！！
    network.eval()
    # import pdb; pdb.set_trace()
    with torch.no_grad():
        for (x, (y, z)) in tqdm(loader, desc="Accuracy"):
            x = x.to(device)
            y = y.to(device)

            for image in x:
                current_epoch_eval_samples.add(get_image_hash(image))

            p = network.predict(x)
            batch_weights = torch.ones(len(x))
            batch_weights = batch_weights.to(device)
            if p.size(1) == 1:
                correct += (p.gt(0).eq(y).float() * batch_weights.view(-1, 1)).sum().item()
            else:
                correct += (p.argmax(1).eq(y).float() * batch_weights).sum().item()
            total += batch_weights.sum().item()
    network.train()

    return correct / total, current_epoch_eval_samples

def accuracy_cc(network, loader, device):
    correct = 0
    total = 0

    # 整个网络全部eval！！
    network.eval()
    # import pdb; pdb.set_trace()
    with torch.no_grad():
        for (x, (y, z)) in tqdm(loader, desc="Accuracy"):
            x = x.to(device)
            y = y.to(device)
            p = network.predict(x)
            batch_weights = torch.ones(len(x))
            batch_weights = batch_weights.to(device)
            if p.size(1) == 1:
                correct += (p.gt(0).eq(y).float() * batch_weights.view(-1, 1)).sum().item()
            else:
                correct += (p.argmax(1).eq(y).float() * batch_weights).sum().item()
            total += batch_weights.sum().item()
    network.train()

    return correct / total

class Tee:
    def __init__(self, fname, mode="a"):
        self.stdout = sys.stdout
        self.file = open(fname, mode)

    def write(self, message):
        self.stdout.write(message)
        self.file.write(message)
        self.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()

class ParamDict(OrderedDict):
    """Code adapted from https://github.com/Alok/rl_implementations/tree/master/reptile.
    A dictionary where the values are Tensors, meant to represent weights of
    a model. This subclass lets you perform arithmetic on weights directly."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, *kwargs)

    def _prototype(self, other, op):
        if isinstance(other, Number):
            return ParamDict({k: op(v, other) for k, v in self.items()})
        elif isinstance(other, dict):
            return ParamDict({k: op(self[k], other[k]) for k in self})
        else:
            raise NotImplementedError

    def __add__(self, other):
        return self._prototype(other, operator.add)

    def __rmul__(self, other):
        return self._prototype(other, operator.mul)

    __mul__ = __rmul__

    def __neg__(self):
        return ParamDict({k: -v for k, v in self.items()})

    def __rsub__(self, other):
        # a- b := a + (-b)
        return self.__add__(other.__neg__())

    __sub__ = __rsub__

    def __truediv__(self, other):
        return self._prototype(other, operator.truediv)


############################################################
# A general PyTorch implementation of KDE. Builds on:
# https://github.com/EugenHotaj/pytorch-generative/blob/master/pytorch_generative/models/kde.py
############################################################

class Kernel(torch.nn.Module):
    """Base class which defines the interface for all kernels."""

    def __init__(self, bw=None):
        super().__init__()
        self.bw = 0.05 if bw is None else bw

    def _diffs(self, test_Xs, train_Xs):
        """Computes difference between each x in test_Xs with all train_Xs."""
        test_Xs = test_Xs.view(test_Xs.shape[0], 1, *test_Xs.shape[1:])
        train_Xs = train_Xs.view(1, train_Xs.shape[0], *train_Xs.shape[1:])
        return test_Xs - train_Xs

    def forward(self, test_Xs, train_Xs):
        """Computes p(x) for each x in test_Xs given train_Xs."""

    def sample(self, train_Xs):
        """Generates samples from the kernel distribution."""


class GaussianKernel(Kernel):
    """Implementation of the Gaussian kernel."""

    def forward(self, test_Xs, train_Xs):
        diffs = self._diffs(test_Xs, train_Xs)
        dims = tuple(range(len(diffs.shape))[2:])
        if dims == ():
            x_sq = diffs ** 2
        else:
            x_sq = torch.norm(diffs, p=2, dim=dims) ** 2

        var = self.bw ** 2
        exp = torch.exp(-x_sq / (2 * var))
        coef = 1. / torch.sqrt(2 * np.pi * var)

        return (coef * exp).mean(dim=1)

    def sample(self, train_Xs):
        # device = train_Xs.device
        noise = torch.randn(train_Xs.shape) * self.bw
        return train_Xs + noise

    def cdf(self, test_Xs, train_Xs):
        mus = train_Xs                                                      # kernel centred on each observation
        sigmas = torch.ones(len(mus), device=test_Xs.device) * self.bw      # bandwidth = stddev
        x_ = test_Xs.repeat(len(mus), 1).T                                  # repeat to allow broadcasting below
        return torch.mean(torch.distributions.Normal(mus, sigmas).cdf(x_))


def estimate_bandwidth(x, method="silverman"):
    x_, _ = torch.sort(x)
    n = len(x_)
    sample_std = torch.std(x_, unbiased=True)

    if method == 'silverman':
        # https://en.wikipedia.org/wiki/Kernel_density_estimation#A_rule-of-thumb_bandwidth_estimator
        iqr = torch.quantile(x_, 0.75) - torch.quantile(x_, 0.25)
        bandwidth = 0.9 * torch.min(sample_std, iqr / 1.34) * n ** (-0.2)

    elif method.lower() == 'gauss-optimal':
        bandwidth = 1.06 * sample_std * (n ** -0.2)

    else:
        raise ValueError(f"Invalid method selected: {method}.")

    return bandwidth


class KernelDensityEstimator(torch.nn.Module):
    """The KernelDensityEstimator model."""

    def __init__(self, train_Xs, kernel='gaussian', bw_select='Gauss-optimal'):
        """Initializes a new KernelDensityEstimator.
        Args:
            train_Xs: The "training" data to use when estimating probabilities.
            kernel: The kernel to place on each of the train_Xs.
        """
        super().__init__()
        self.train_Xs = train_Xs
        self._n_kernels = len(self.train_Xs)

        if bw_select is not None:
            self.bw = estimate_bandwidth(self.train_Xs, bw_select)
        else:
            self.bw = None

        if kernel.lower() == 'gaussian':
            self.kernel = GaussianKernel(self.bw)
        else:
            raise NotImplementedError(f"'{kernel}' kernel not implemented.")

    @property
    def device(self):
        return self.train_Xs.device

    # TODO(eugenhotaj): This method consumes O(train_Xs * x) memory. Implement an iterative version instead.
    def forward(self, x):
        return self.kernel(x, self.train_Xs)

    def sample(self, n_samples):
        idxs = np.random.choice(range(self._n_kernels), size=n_samples)
        return self.kernel.sample(self.train_Xs[idxs])

    def cdf(self, x):
        return self.kernel.cdf(x, self.train_Xs)


############################################################
# PyTorch implementation of 1D distributions.
############################################################

EPS = 1e-16


class Distribution1D:
    def __init__(self, dist_function=None):
        """
        :param dist_function: function to instantiate the distribution (self.dist).
        :param parameters: list of parameters in the correct order for dist_function.
        """
        self.dist = None
        self.dist_function = dist_function

    @property
    def parameters(self):
        raise NotImplementedError

    def create_dist(self):
        if self.dist_function is not None:
            return self.dist_function(*self.parameters)
        else:
            raise NotImplementedError("No distribution function was specified during intialization.")

    def estimate_parameters(self, x):
        raise NotImplementedError

    def log_prob(self, x):
        return self.create_dist().log_prob(x)

    def cdf(self, x):
        return self.create_dist().cdf(x)

    def icdf(self, q):
        return self.create_dist().icdf(q)

    def sample(self, n=1):
        if self.dist is None:
            self.dist = self.create_dist()
        n_ = torch.Size([]) if n == 1 else (n,)
        return self.dist.sample(n_)

    def sample_n(self, n=10):
        return self.sample(n)


def continuous_bisect_fun_left(f, v, lo, hi, n_steps=32):
    val_range = [lo, hi]
    k = 0.5 * sum(val_range)
    for _ in range(n_steps):
        val_range[int(f(k) > v)] = k
        next_k = 0.5 * sum(val_range)
        if next_k == k:
            break
        k = next_k
    return k


class Normal(Distribution1D):
    def __init__(self, location=0, scale=1):
        self.location = location
        self.scale = scale
        super().__init__(torch.distributions.Normal)

    @property
    def parameters(self):
        return [self.location, self.scale]

    def estimate_parameters(self, x):
        mean = sum(x) / len(x)
        var = sum([(x_i - mean) ** 2 for x_i in x]) / (len(x) - 1)
        self.location = mean
        self.scale = torch.sqrt(var + EPS)

    def icdf(self, q):
        if q >= 0:
            return super().icdf(q)

        else:
            # To get q *very* close to 1 without numerical issues, we:
            # 1) Use q < 0 to represent log(y), where q = 1 - y.
            # 2) Use the inverse-normal-cdf approximation here:
            #    https://math.stackexchange.com/questions/2964944/asymptotics-of-inverse-of-normal-cdf
            log_y = q
            return self.location + self.scale * math.sqrt(-2 * log_y)


class Nonparametric(Distribution1D):
    def __init__(self, use_kde=True, bw_select='Gauss-optimal'):
        self.use_kde = use_kde
        self.bw_select = bw_select
        self.bw, self.data, self.kde = None, None, None
        super().__init__()

    @property
    def parameters(self):
        return []

    def estimate_parameters(self, x):
        self.data, _ = torch.sort(x)

        if self.use_kde:
            self.kde = KernelDensityEstimator(self.data, bw_select=self.bw_select)
            self.bw = torch.ones(1, device=self.data.device) * self.kde.bw

    def icdf(self, q):
        if not self.use_kde:
            # Empirical or step CDF. Differentiable as torch.quantile uses (linear) interpolation.
            return torch.quantile(self.data, float(q))

        if q >= 0:
            # Find quantile via binary search on the KDE CDF
            lo = torch.distributions.Normal(self.data[0], self.bw[0]).icdf(q)
            hi = torch.distributions.Normal(self.data[-1], self.bw[-1]).icdf(q)
            return continuous_bisect_fun_left(self.kde.cdf, q, lo, hi)

        else:
            # To get q *very* close to 1 without numerical issues, we:
            # 1) Use q < 0 to represent log(y), where q = 1 - y.
            # 2) Use the inverse-normal-cdf approximation here:
            #    https://math.stackexchange.com/questions/2964944/asymptotics-of-inverse-of-normal-cdf
            log_y = q
            v = torch.mean(self.data + self.bw * math.sqrt(-2 * log_y))
            return v

# --------------------------------------------------------
# LARS optimizer, implementation from MoCo v3:
# https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------

class LARS(torch.optim.Optimizer):
    """
    LARS optimizer, no rate scaling or weight decay for parameters <= 1D.
    """
    def __init__(self, params, lr=0, weight_decay=0, momentum=0.9, trust_coefficient=0.001):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, trust_coefficient=trust_coefficient)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                dp = p.grad

                if dp is None:
                    continue

                if p.ndim > 1: # if not normalization gamma/beta or bias
                    dp = dp.add(p, alpha=g['weight_decay'])
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(param_norm > 0.,
                                    torch.where(update_norm > 0,
                                    (g['trust_coefficient'] * param_norm / update_norm), one),
                                    one)
                    dp = dp.mul(q)

                param_state = self.state[p]
                if 'mu' not in param_state:
                    param_state['mu'] = torch.zeros_like(p)
                mu = param_state['mu']
                mu.mul_(g['momentum']).add_(dp)
                p.add_(mu, alpha=-g['lr'])


############################################################
# Supervised Contrastive Loss implementation from:
# https://arxiv.org/abs/2004.11362
############################################################
class SupConLossLambda(torch.nn.Module):
    def __init__(self, lamda: float=0.5, temperature: float=0.07):
        super(SupConLossLambda, self).__init__()
        self.temperature = temperature
        self.lamda = lamda

    def forward(self, features: torch.Tensor, labels: torch.Tensor, domain_labels: torch.Tensor) -> torch.Tensor:
        batch_size, _ = features.shape
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
        # create a lookup table for pairwise dot prods
        pairwise_dot_prods = torch.matmul(normalized_features, normalized_features.T)/self.temperature
        loss = 0
        nans = 0
        for i, (label, domain_label) in enumerate(zip(labels, domain_labels)):

            # take the positive and negative samples wrt in/out domain            
            cond_pos_in_domain = torch.logical_and(labels==label, domain_labels == domain_label) # take all positives
            cond_pos_in_domain[i] = False # exclude itself
            cond_pos_out_domain = torch.logical_and(labels==label, domain_labels != domain_label)
            cond_neg_in_domain = torch.logical_and(labels!=label, domain_labels == domain_label)
            cond_neg_out_domain = torch.logical_and(labels!=label, domain_labels != domain_label)

            pos_feats_in_domain = pairwise_dot_prods[cond_pos_in_domain]
            pos_feats_out_domain = pairwise_dot_prods[cond_pos_out_domain]
            neg_feats_in_domain = pairwise_dot_prods[cond_neg_in_domain]
            neg_feats_out_domain = pairwise_dot_prods[cond_neg_out_domain]


            # calculate nominator and denominator wrt lambda scaling
            scaled_exp_term = torch.cat((self.lamda * torch.exp(pos_feats_in_domain[:, i]), (1 - self.lamda) * torch.exp(pos_feats_out_domain[:, i])))
            scaled_denom_const = torch.sum(torch.cat((self.lamda * torch.exp(neg_feats_in_domain[:, i]), (1 - self.lamda) * torch.exp(neg_feats_out_domain[:, i]), scaled_exp_term))) + 1e-5

            # nof positive samples
            num_positives = pos_feats_in_domain.shape[0] + pos_feats_out_domain.shape[0] # total positive samples
            log_fraction = torch.log((scaled_exp_term / scaled_denom_const) + 1e-5) # take log fraction
            loss_i = torch.sum(log_fraction) / num_positives
            if torch.isnan(loss_i):
                nans += 1
                continue
            loss -= loss_i # sum and average over num positives
        return loss/(batch_size-nans+1) # avg over batch




################hgb add################
import csv
import os


# def save_checkpoint(model, optimizer, epoch, args, is_best=False):
#     checkpoint = {
#         'model': model.state_dict(),
#         'optimizer': optimizer.state_dict(),
#         'epoch': epoch,
#         'args': args
#     }
#     if is_best:
#         torch.save(checkpoint, os.path.join(args.output_dir, 'model_best.pth'))
#     else:
#         torch.save(checkpoint, os.path.join(args.output_dir, 'checkpoint.pth'))

import os
import torch
import csv
import pandas as pd


import os
import torch
import csv

import os
import re
def check_epoch(models_acc, patience=5, all_epoch_threshold=40):
    
    max_acc = max(models_acc)  # 找到当前的最大准确率
    max_acc_epoch = models_acc.index(max_acc)  # 找到最大准确率所在的 epoch
    current_epoch = len(models_acc) - 1  # 当前 epoch 是列表的最后一个元素

    if current_epoch >= all_epoch_threshold:
        return True
    
    if len(models_acc) < patience + 1:
        # 如果 epoch 数不足 patience + 1，无法判断，继续训练
        return False
    
    # 如果最后一个 epoch 距离最大准确率的 epoch 已经超过 patience
    if current_epoch - max_acc_epoch >= patience:
        return True
    
    return False

def get_next_filename(base_name, file_dir, extension=".csv"):
    # 用正则表达式查找文件名中最后的数字部分
    pattern = re.compile(rf"{re.escape(base_name)}_(\d+){re.escape(extension)}")

    # 获取目录下所有符合条件的文件
    existing_files = [f for f in os.listdir(file_dir) if pattern.match(f)]
    
    if not existing_files:
        # 如果没有符合条件的文件，返回 base_name_0.csv
        return f"{base_name}_0{extension}"
    
    # 从现有文件中提取数字，并找到最大的数字
    max_index = max([int(pattern.match(f).group(1)) for f in existing_files])
    
    # 返回下一个文件名
    return f"{base_name}_{max_index + 1}{extension}"

def save_checkpoint(env, final_ckp_dir, epoch, algorithm_state, loss, major_metric, args):
    # import pdb; pdb.set_trace()
    final_ckp_file = get_next_filename("checkpoint", final_ckp_dir, extension=".pth")
    final_ckp_path = os.path.join(final_ckp_dir, final_ckp_file)
    # 1. 如果达到某个条件（例如：在特定 epoch 或在验证精度达到某个阈值时），可以选择保存检查点
    if epoch % args.ckp_frequency == 0:
        checkpoint = {
            'algorithm_state_dict': algorithm_state,
            'agrs': args,
            'loss': loss,  # 假设第一个元素是损失
            'major_metric':major_metric,  # 假设最后一个元素是主要指标
            'epoch': epoch
        }
        checkpoint_save_path = final_ckp_path
        torch.save(checkpoint, checkpoint_save_path)
        print(f"The checkpoint saved to  {checkpoint_save_path}")

        # 4. 更新 latest_checkpoint 和 best_checkpoint
        latest_checkpoint_path = os.path.join(final_ckp_dir, f"env{env}_latest_checkpoint.pth")
        torch.save(checkpoint, latest_checkpoint_path)  # 保存最新的 checkpoint
        print(f"latest checkpoint saved to {latest_checkpoint_path}")
        
        # 如果是最佳模型，更新 best_checkpoint
        # 假设 write_list[-1] 是用于比较的指标，检查是否是最优模型
        best_checkpoint_path = os.path.join(final_ckp_dir, f"env{env}_best_checkpoint.pth")
        if not os.path.exists(best_checkpoint_path):
            best_checkpoint = checkpoint
            torch.save(best_checkpoint, best_checkpoint_path)
            print(f"first best checkpoint saved to {best_checkpoint_path}")
        else:
            best_checkpoint = torch.load(best_checkpoint_path)
            former_best_metric = best_checkpoint['major_metric']
            current_metric = checkpoint['major_metric']
            
            # 如果当前的 major_metric 更好，则更新 best_checkpoint
            if current_metric > former_best_metric:
                best_checkpoint = checkpoint
                torch.save(best_checkpoint, best_checkpoint_path)
                print(f"The best checkpoint saved to {best_checkpoint_path}")
                # 合并已存在的文件（如果有的话)

def merge_allcsv_files(csv_file_path, file_base_name, max_epoch, epoch_patience, args):
    # 获取所有符合 file_base_name_*.csv 模式的文件
    all_files = os.listdir(csv_file_path)
    pattern = re.compile(rf"{re.escape(file_base_name)}_(\d+)\.csv")
    test_files = [f for f in all_files if pattern.match(f)]
    
    # 检查是否存在上次合并的文件
    combined_data = pd.DataFrame()
    max_number = -1
    combined_file_pattern = re.compile(rf"{re.escape(file_base_name)}_(\d+)_combined\.csv")
    combined_files = [f for f in all_files if combined_file_pattern.match(f)]
    
    if combined_files:
        # 找到最新的 combined 文件
        latest_combined_file = max(combined_files, key=lambda f: int(combined_file_pattern.match(f).group(1)))
        latest_combined_path = os.path.join(csv_file_path, latest_combined_file)
        combined_data = pd.read_csv(latest_combined_path)
        max_number = int(combined_file_pattern.match(latest_combined_file).group(1))
        print(f"loaded the former time file : {latest_combined_file}")
    
    # 合并新的文件
    for file in test_files:
        match = pattern.match(file)
        if match:
            number = int(match.group(1))
            if number > max_number:
                file_path = os.path.join(csv_file_path, file)  # 拼接文件的完整路径
                if os.path.exists(file_path):
                    print(f"combined file : {file}")
                    df = pd.read_csv(file_path)
                    combined_data = pd.concat([combined_data, df], ignore_index=True)
                    max_number = number
    
    # 去除重复的 epoch 行，保留每个 epoch 的第一行
    combined_data = combined_data.drop_duplicates(subset=['Epoch'], keep='first')
    
    # 保存合并后的文件，文件名中包含最后一个文件的数字
    output_file_with_number = f"{file_base_name}_{max_number}_combined.csv"
    combined_data.to_csv(os.path.join(csv_file_path, output_file_with_number), index=False)
    print(f"all file combined to  {output_file_with_number}")

    # 读取合并后的文件并提取最后一列的 accuracy 值
    combined_data = pd.read_csv(os.path.join(csv_file_path, output_file_with_number))
    accuracy_values = combined_data.iloc[:, -1]  # 提取最后一列
    if accuracy_values.empty:
        return []
    
    else:
        if pd.isna(accuracy_values.iloc[-1]):
            accuracy_values = accuracy_values.drop(accuracy_values.index[-1]).reset_index(drop=True)

        if max_epoch and epoch_patience:
            max_epoch = max_epoch * args.ckp_frequency
            # 获取最新的test文件
            # 获取最大值的索引
            max_index = accuracy_values.idxmax()
            # 获取最后一行的索引
            last_index = accuracy_values.index[-1]

            latest_combined_file = os.path.join(csv_file_path, f"{file_base_name}_{max_number}_combined.csv")
            if os.path.exists(latest_combined_file):
                df_latest = pd.read_csv(latest_combined_file)
                # 删除最后一行
                # 如果最后一行是 done，则删除用来检查内容！！
                if check_done_marker(latest_combined_file):
                    df_latest = df_latest.iloc[:-1]
                # 检查倒数第二行第一个epoch的值
                last_epoch_value = int(df_latest.iloc[-1, 0])
                # import pdb; pdb.set_trace()
                if last_epoch_value < max_epoch and (last_index - max_index) < epoch_patience:
                    # 不再加上done行
                    df_latest.to_csv(latest_combined_file, index=False)
                else:
                    # 重新加上done行
                    new_row = pd.DataFrame([['done'] + [None] * (df_latest.shape[1] - 1)], columns=df_latest.columns)
                    df_latest = df_latest.dropna(axis=1, how='all')
                    df_latest = pd.concat([df_latest, new_row]).reset_index(drop=True)
                    df_latest.to_csv(latest_combined_file, index=False)

        # 删除之前的 combined 文件，保留最新的
        for file in combined_files:
            if file != output_file_with_number:
                os.remove(os.path.join(csv_file_path, file))
                print(f"deleted the old combined file: {file}")

        return accuracy_values.to_list()

def generate_and_make_final_dir(output_dir, code_name, args, important_params_list, circle_param):
    # 过滤出重要的参数
    filtered_params_dict = {k: v for k, v in args.items() if k in important_params_list}
    param_str = "_".join([f"{k}v{v}" for k, v in filtered_params_dict.items()])
    final_csv_dir = os.path.join(output_dir,code_name,"tables", param_str, circle_param)
    final_ckp_dir = os.path.join(output_dir,code_name,"checkpoints", param_str, circle_param)
    os.makedirs(final_csv_dir, exist_ok=True)
    os.makedirs(final_ckp_dir, exist_ok=True)
    return final_csv_dir, final_ckp_dir

def check_done_marker(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'r') as file:
            reader = csv.reader(file)
            last_row = None
            for row in reader:
                last_row = row
            # import pdb; pdb.set_trace()
            if last_row and set("done").issubset(set(last_row[0].lower())):
                return True
            return False
    else:
        return False    

def from_csv_get_checkpoint(checkpoint_dir, checkpoint_type="latest"):

    checkpoint_files = os.listdir(checkpoint_dir)
    
    # 获取最新的 checkpoint 文件
    if checkpoint_type == "latest":
        for file in checkpoint_files:
            if "latest" in file:
                latest_checkpoint = torch.load(os.path.join(checkpoint_dir, file))
                return latest_checkpoint
    
    # 获取最佳的 checkpoint 文件
    elif checkpoint_type == "best":
        for file in checkpoint_files:
            if "best" in file:
                best_checkpoint = torch.load(os.path.join(checkpoint_dir, file))
                return best_checkpoint
    

def tensor_to_list(a):
    return torch.as_tensor(a).detach().cpu().numpy().tolist()

def cosine_similarity(x, y):
    return torch.sum(x * y) / (torch.sqrt(torch.sum(x ** 2)) * torch.sqrt(torch.sum(y ** 2)))

def cosine_distance(x, y):
    return 1 - cosine_similarity(x, y)

def manhattan_distance(x, y):
    return torch.mean(torch.abs(x - y))

def chebyshev_distance(x, y):
    return torch.max(torch.abs(x - y))

def bray_curtis_distance(x, y):
    return torch.sum(torch.abs(x - y)) / torch.sum(torch.abs(x + y))

def euclidean_distance(x, y):
    return torch.sqrt(torch.sum((x - y) ** 2))

from torch.utils.data import DataLoader
def split_outin_and_get_loaders(dataset, hparams, args):
    in_splits = []
    in_splits_num = []
    out_splits = []
    for env_i, env in enumerate(dataset):
        # 先shuffle，再前后分！（两个dataset类）,n越大前者out越大
        out, in_ = split_dataset(env,
            int(len(env)*args.holdout_fraction),
            seed_hash(args.trial_seed, env_i))
        in_splits.append(in_)
        # import pdb; pdb.set_trace()
        in_splits_num.append(len(in_))
        out_splits.append(out)

    train_loaders_list = [DataLoader(
        dataset=env,
        batch_size=hparams['batch_size'],
        shuffle=False,
        num_workers=dataset.N_WORKERS,
        drop_last=False)
        for env in in_splits]
    eval_loaders_list = [DataLoader(
        dataset=env,
        batch_size=1024,
        shuffle=False,
        num_workers=dataset.N_WORKERS)
        for env in (out_splits)]
    
    return in_splits, out_splits, in_splits_num, train_loaders_list, eval_loaders_list

def only_get_loaders(dataset, hparams, args):
    # import pdb; pdb.set_trace()
    train_loaders_list = [DataLoader(
        dataset=env,
        batch_size=hparams['batch_size'],
        shuffle=False,
        num_workers=dataset.N_WORKERS,
        ## 设置了保持进程！
        persistent_workers=False,
        drop_last=False)
        for env in dataset.train_datasets]
    eval_loaders_list = [DataLoader(
        dataset=env,
        batch_size=1024,
        shuffle=False,
        ## worker=0会tqdm很快速！！
        persistent_workers=False,
        num_workers=2)
        for env in dataset.eval_datasets]
    
    return train_loaders_list, eval_loaders_list

import numpy as np
from cvxopt import matrix, solvers
solvers.options['show_progress'] = False
# solvers.options['feastol'] = 1e-4
# solvers.options['abstol'] = 1e-4
# solvers.options['reltol'] = 1e-4
import time 
def solve_quadratic_problem(A, alpha_upbound):
    # import pdb; pdb.set_trace()
    """
    Solve the quadratic problem min_x (1/2) * x^T * A * x
    for the last n dimensions of x.

    Parameters:
    A (numpy.ndarray): The matrix A in the quadratic form.
    n (int): The number of dimensions to solve for.

    Returns:
    numpy.ndarray: The solution vector x.
    """
    m = A.shape[1]
    P = 2 * matrix(A.detach().cpu().numpy().astype(np.double))
    k = matrix(1.0 * np.zeros(m))
    G1 = -1.0 * np.eye(m)
    G2 = 1.0 * np.eye(m)
    G = matrix(np.vstack((G1, G2)))
    h1 = np.zeros(m).reshape((-1,1))
    h2 = alpha_upbound.reshape((-1,1))
    h= matrix(np.vstack((h1, h2)))
    r = matrix(1.0 * np.ones(m), (1, m))
    b = matrix(1.0)
    sol = solvers.qp(P, k, G, h, r, b)
    x = np.array(sol['x']).flatten()
    return x[-m:]
def solve_quadratic_problem_cc(A):
    # import pdb; pdb.set_trace()
    """
    Solve the quadratic problem min_x (1/2) * x^T * A * x
    for the last n dimensions of x.

    Parameters:
    A (numpy.ndarray): The matrix A in the quadratic form.
    n (int): The number of dimensions to solve for.

    Returns:
    numpy.ndarray: The solution vector x.
    """
    m = A.shape[1]
    P = 2 * matrix(A.detach().cpu().numpy().astype(np.double))
    k = matrix(1.0 * np.zeros(m))
    # cc: 这里不需要设上界
    # G1 = -1.0 * np.eye(m)
    # G2 = 1.0 * np.eye(m)
    # G = matrix(np.vstack((G1, G2)))
    G = matrix(-1.0 * np.eye(m))
    # h1 = np.zeros(m).reshape((-1,1))
    # h2 = alpha_upbound.reshape((-1,1))
    # h= matrix(np.vstack((h1, h2)))
    h = matrix(np.zeros(m).reshape((-1,1)))
    r = matrix(1.0 * np.ones(m), (1, m))
    b = matrix(1.0)
    sol = solvers.qp(P, k, G, h, r, b)
    x = np.array(sol['x']).flatten()
    # cc: 返回最优t
    y = sol['primal objective']
    return x[-m:], y

# def get_multis_optimal_m(is_targets, src_tasks_num, in_splits_num, models_params, target_fisher_info_vector_list, target_sample_size, device, logger, args):
#     # import pdb; pdb.set_trace()
#     logger.info(f"target_fisher_info_vector_mean: {torch.mean(torch.hstack(target_fisher_info_vector_list), dim=1, keepdim=True)}")
#     logger.info(f"target_fisher_info_vector_sum: {torch.sum(torch.hstack(target_fisher_info_vector_list), dim=1,keepdim=True)}")
#     # import pdb; pdb.set_trace()
#     temp_gtg = torch.as_tensor([[0]], dtype= torch.float).to(device)
#     for fisher_vector in target_fisher_info_vector_list:
#         temp_gtg += fisher_vector.t() @ fisher_vector
#     temp_gtg /= target_fisher_info_vector_list[0].shape[0]
#     logger.info(f"target_fisher_info_vector_temp_gtg: {temp_gtg}")

#     target_params = [param for param, is_target in zip(models_params, is_targets) if is_target]
#     source_params = [param for param, is_target in zip(models_params, is_targets) if not is_target]
#     # 计算差值
#     model_param_diffs = [[source_param - target_param for source_param in source_params] for target_param in target_params][0]
#     del target_params, source_params

#     model_param_diffs = torch.stack(model_param_diffs) # 变为 torch.Size([4, 11176512])
#     model_param_distn2 = (model_param_diffs.t()**2).mean(dim=0)
#     logger.info(f"model_param_distn2: {model_param_distn2}")
#     model_param_distqqt = model_param_diffs @ model_param_diffs.t()
#     logger.info(f"model_param_distqqt: {model_param_distqqt}")
    
#     A = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[0]).to(device) # 变为 torch.Size([4, 4])
#     # import pdb; pdb.set_trace()
#     for fisher_info_vector in target_fisher_info_vector_list: # fisher vector 为 torch.Size([11176512,1])
#         A  += model_param_diffs @ fisher_info_vector @ fisher_info_vector.t() @ model_param_diffs.t() # 变为 torch.Size([4, 11176512])
#     # batch间平均, 除以batch个数（总而言之除以了样本数）
#     A = A / len(target_fisher_info_vector_list) 
#     logger.info(f"A: {A}")
#     # target_fisher_info_expanded = target_fisher_info.unsqueeze(0).expand(model_param_diff_kdim.shape[1],model_param_diff_kdim.shape[1])  # 变为 [268650, 1]
#     print(A.shape)
#     # 解决优化问题
#     A= A.double()

#     # ------------------------------------Compute multis_optimal S--------------------------------
#     min_equation_result = torch.as_tensor(float('inf')).to(device)
#     min_distribution_of_alpha = torch.zeros(1, src_tasks_num).to(device)
#     m_optimal = -1
#     min_trace_term = -1
#     n0 = target_sample_size
#     d = model_param_diffs.shape[1]
#     src_in_splits_num = [value for value, is_target in zip(in_splits_num, is_targets) if not is_target]
#     all_in_=sum(src_in_splits_num)
#     for S in [1] + list(range(round((all_in_)/1000), all_in_ + 1, round((all_in_)/1000))):
#         alpha_upbound = np.zeros(src_tasks_num)
#         # import pdb; pdb.set_trace()
#         for i in range(src_tasks_num):
#             if S<=src_in_splits_num[i]:
#                 alpha_upbound[i] = 1
#             else:
#                 alpha_upbound[i] = src_in_splits_num[i]/S
#         distribution_of_alpha = torch.as_tensor(solve_quadratic_problem(A,alpha_upbound), dtype= torch.double).to(device)
#         # distribution_of_alpha = distribution_of_alpha/1.2
#         trace_term = distribution_of_alpha.view(1, -1) @ A @ distribution_of_alpha.view(-1, 1)
#         equation_result = (1/(n0+S) + (S**2 * trace_term)/(d*(n0+S)**2)) * d/2
#         # if S in [1, all_in_ /2 , all_in_]:
#         logger.info(f"S:{S},distribution_of_alpha: {distribution_of_alpha}")
#         logger.info(f"S:{S},equation_result: {equation_result}")
#         logger.info(f"S:{S},trace_term: {trace_term}")
        
#         if equation_result < min_equation_result:
#             min_equation_result = equation_result
#             min_distribution_of_alpha = distribution_of_alpha
#             m_optimal = S
#             min_trace_term = trace_term
#     # sorted_equation_result_list = sorted(equation_result_list.items(), key=lambda item: item[1])
#     # print(sorted_equation_result_list)
#     #        [(3, tensor([[1396.1451]], device='cuda:0', dtype=torch.float64,
#     #        grad_fn=<DivBackward0>)), (2, tensor([[1396.4940]], device='cuda:0', dtype=torch.float64,
#     #        grad_fn=<DivBackward0>)), (1, tensor([[1396.8430]], device='cuda:0', dtype=torch.float64,
#     #        grad_fn=<DivBackward0>))]
#     # min_equation_result = sorted_equation_result_list[0][1]
#     logger.info(f"min_equation_result: {min_equation_result}")
#     logger.info(f"min_distribution_of_alpha: {min_distribution_of_alpha}")
#     logger.info(f"m_optimal:{m_optimal}")
#     # -------------------------------------------------------------------------------------------
#     optimal_m_multis = m_optimal * min_distribution_of_alpha

#     return model_param_diffs, A, min_distribution_of_alpha, min_trace_term, optimal_m_multis, m_optimal

# from torch.autograd import Variable
# def get_target_fisher_info(algorithm, train_loader, device, logger):
#     # import pdb; pdb.set_trace()
#     algorithm.eval()
#     d_dimension = sum(p.numel() for p in list(algorithm.parameters()))
#     fisher_info_vector_list = []

#     for j, (x, y) in enumerate(train_loader):
#         step_start_time = time.time()
#         # 每一步step只拿一个batch的数据来算！！
#         minibatches= [(x.to(device), y.to(device))]

#         update_start_time = time.time()
#         model_grads = algorithm.update_for_fisher(minibatches)
#         # 一个模型的一个batch的fisher_vector
#         fisher_info_vector = [g/len(x)**(1/2) for g in model_grads]
#         # import pdb; pdb.set_trace()

#         layer_minmax_fisher_info_vector = []
#         for fisher_value in fisher_info_vector:
#             x_min = torch.min(fisher_value)
#             x_max = torch.max(fisher_value)
#             ## 归一化到(0,1 )区间
#             # normalized_fisher_value = (fisher_value - x_min) / (x_max - x_min)
#             # 归一化到 [-1, 1] 区间
#             normalized_fisher_value = 2 * (fisher_value - x_min) / (x_max - x_min) - 1
#             # normalized_fisher_value *= src_tasks_num
#             layer_minmax_fisher_info_vector.append(normalized_fisher_value)
#         # layer_minmax_fisher_info_vector= fisher_info_vector
#         # 删除上面一行后再去掉中间注释则可以回原状态
#         layer_minmax_fisher_info_vector_tensor = torch.cat([norm_p.view(-1,1) for norm_p in layer_minmax_fisher_info_vector])

#         # import pdb; pdb.set_trace()
#         if j==0 or j==len(train_loader)-1:
#             logger.info(f"batch_th: {j}, all_minmax_norm_fisher_vector: {layer_minmax_fisher_info_vector_tensor}")
#         fisher_info_vector_list.append(layer_minmax_fisher_info_vector_tensor)

#     return fisher_info_vector_list, d_dimension

def fisher_and_get_multis_optimal_m(notnone_grads_idx, algorithm, train_loader,is_targets, src_tasks_num, in_splits_num, models_params, target_sample_size, device, logger, args, hparams):    
    # import pdb; pdb.set_trace()
    d_dimension = sum(p.numel() for i, p in enumerate(algorithm.parameters()) if i in notnone_grads_idx)
    target_params = [torch.cat([params[i].view(-1) for i in notnone_grads_idx]) for params, is_target in zip(models_params, is_targets) if is_target]
    source_params = [torch.cat([params[i].view(-1) for i in notnone_grads_idx]) for params, is_target in zip(models_params, is_targets) if not is_target]
    # 计算差值
    # import pdb; pdb.set_trace()
    distances_list = [cosine_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [manhattan_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [chebyshev_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [bray_curtis_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [euclidean_distance(source_param, target_params[0]) for source_param in source_params ]
    # logger.info(f"cosine_distances: {cosine_distances}")
    # logger.info(f"per_manhattan_distances: {per_manhattan_distances}")
    # logger.info(f"chebyshev_distances: {chebyshev_distances}")
    # logger.info(f"bray_curtis_distances: {bray_curtis_distances}")
    # logger.info(f"euclidean_distances: {euclidean_distances}")
    model_param_diffs = [source_param - target_params[0] for source_param in source_params ]
    del target_params, source_params

    distances_list += [torch.mean(model_param_diff) for model_param_diff in model_param_diffs]
    distances_list += [torch.std(model_param_diff) for model_param_diff in model_param_diffs]
    distances_list += [torch.mean(torch.pow(model_param_diff,2)) for model_param_diff in model_param_diffs]
    distances_list += [torch.std(torch.pow(model_param_diff,2)) for model_param_diff in model_param_diffs]

    # logger.info(f"ecmodl_per_sub_param_diffs: {ecmodl_per_sub_param_diffs}")
    # logger.info(f"ecmodl_per_pow2_param_diffs: {ecmodl_per_pow2_param_diffs}")
    # logger.info(f"ecmodl_per_sub_std_param_diffs: {ecmodl_per_sub_std_param_diffs}")
    # logger.info(f"ecmodl_per_pow2_std_param_diffs: {ecmodl_per_pow2_std_param_diffs}")

    model_param_diffs = torch.stack(model_param_diffs).double() # 变为 torch.Size([4, 11176512])

    distances_list += [torch.sum(model_param_diffs)]

    model_param_distn2 = (model_param_diffs.t()**2).mean(dim=0)
    logger.info(f"model_param_distn2: {model_param_distn2}")
    model_param_distqqt = model_param_diffs @ model_param_diffs.t()
    logger.info(f"model_param_distqqt: {model_param_distqqt}")

    A = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[0], dtype=torch.double).to(device) # 变为 torch.Size([4, 4])
    # tmp1 = torch.zeros(model_param_diffs.shape[0], 1).to(device)
    # tmp2 = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[1]).to(device)
    # tmp3 = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[0]).to(device)

    algorithm.eval()
    # import pdb; pdb.set_trace()
    for j, (x, y) in enumerate(train_loader):
        # import pdb; pdb.set_trace()
        step_start_time = time.time()
        # 每一步step只拿一个batch的数据来算！！
        minibatches= [(x.to(device), y.to(device))]

        update_start_time = time.time()
        notnone_grads, _ = algorithm.update_for_fisher(minibatches)
        del minibatches
        # 一个模型的一个batch的fisher_vector
        with torch.no_grad():
            fisher_info_vector = [g.double()/len(x)**(1/2) for g in notnone_grads]
            # import pdb; pdb.set_trace()

            layer_minmax_fisher_info_vector = []
            for fisher_value in fisher_info_vector:
                x_min = torch.min(fisher_value)
                x_max = torch.max(fisher_value)
                ## 归一化到(0,1 )区间
                # normalized_fisher_value = (fisher_value - x_min) / (x_max - x_min)
                # 归一化到 [-1, 1] 区间
                # if hparams["vit"]:
                normalized_fisher_value = 2 * (fisher_value - x_min) / (x_max - x_min) - 1
                # elif hparams["res"]:
                #     normalized_fisher_value = ((fisher_value - x_min) / (x_max - x_min) - 0.5)/(src_tasks_num)
                    # print("res ")
                # else:
                #     raise ValueError("vit or res")
                # normalized_fisher_value *= 1/5s
                layer_minmax_fisher_info_vector.append(normalized_fisher_value.double())
            # layer_minmax_fisher_info_vector= fisher_info_vector
            # 删除上面一行后再去掉中间注释则可以回原状态
            layer_minmax_fisher_info_vector_tensor = torch.cat([norm_p.view(-1,1) for norm_p in layer_minmax_fisher_info_vector]).double()

            # import pdb; pdb.set_trace()
            if j==0 or j==len(train_loader)-1:
                logger.info(f"batch_th: {j}, all_minmax_norm_fisher_vector: {layer_minmax_fisher_info_vector_tensor}")
            
            # logger.info(f"target_fisher_info_vector_mean: {torch.mean(torch.hstack(target_fisher_info_vector_list), dim=1, keepdim=True)}")
            # logger.info(f"target_fisher_info_vector_sum: {torch.sum(torch.hstack(target_fisher_info_vector_list), dim=1,keepdim=True)}")
            # import pdb; pdb.set_trace()
            temp_gtg = (layer_minmax_fisher_info_vector_tensor.t() @ layer_minmax_fisher_info_vector_tensor)/d_dimension
            logger.info(f"target_fisher_info_vector_temp_gtg: {temp_gtg}")
        
            # import pdb; pdb.set_trace()
            # # fisher vector 为 torch.Size([11176512,1])
            # torch.cuda.empty_cache() 

            # torch.matmul(model_param_diffs, layer_minmax_fisher_info_vector_tensor,out=tmp1)
            # torch.matmul(tmp1, layer_minmax_fisher_info_vector_tensor.t(),out=tmp2)
            # torch.matmul(tmp2, model_param_diffs.t(),out=tmp3)
            # A.add_(tmp3) 
            A.add_(model_param_diffs @ layer_minmax_fisher_info_vector_tensor @ layer_minmax_fisher_info_vector_tensor.t() @ model_param_diffs.t()) # 变为 torch.Size([4, 11176512])
            # batch间平均, 除以batch个数（总而言之除以了样本数）
    A /= len(train_loader) 
    logger.info(f"A: {A}")
    # target_fisher_info_expanded = target_fisher_info.unsqueeze(0).expand(model_param_diff_kdim.shape[1],model_param_diff_kdim.shape[1])  # 变为 [268650, 1]
    print(A.shape)
    # 解决优化问题
    A= A.double()

    # ------------------------------------Compute multis_optimal S--------------------------------
    min_equation_result = torch.as_tensor(float('inf')).to(device)
    min_distribution_of_alpha = torch.zeros(1, src_tasks_num).to(device)
    m_optimal = -1
    min_trace_term = -1
    n0 = target_sample_size
    d = model_param_diffs.shape[1]
    src_in_splits_num = [value for value, is_target in zip(in_splits_num, is_targets) if not is_target]
    all_in_=sum(src_in_splits_num)
    # import pdb; pdb.set_trace()
    for S in [1] + list(range(round((all_in_)/1000), all_in_ + 1, round((all_in_)/1000))):
        alpha_upbound = np.zeros(src_tasks_num)
        # import pdb; pdb.set_trace()
        for i in range(src_tasks_num):
            if S<=src_in_splits_num[i]:
                alpha_upbound[i] = 1
            else:
                alpha_upbound[i] = src_in_splits_num[i]/S
        # import pdb; pdb.set_trace()
        distribution_of_alpha = torch.as_tensor(solve_quadratic_problem(A,alpha_upbound), dtype= torch.double).to(device)
        # distribution_of_alpha = distribution_of_alpha/1.2
        trace_term = distribution_of_alpha.view(1, -1) @ A @ distribution_of_alpha.view(-1, 1)

        if args.test_envs[0] == 0:
            lamda=args.lamda
        elif args.test_envs[0] == 1:
            lamda=args.lamda
        elif args.test_envs[0] == 2:
            lamda=args.lamda
        elif args.test_envs[0] == 3:
            lamda=args.lamda
        elif args.test_envs[0] == 4:
            lamda=args.lamda
        elif args.test_envs[0] == 5:
            lamda=args.lamda
        
        equation_result = (1/(n0+S) + (S**2 * trace_term)/(d*(n0+S)**2)) * d/2 + lamda/S
        if S in [1, all_in_ /2 , all_in_]:
            logger.info(f"S:{S},distribution_of_alpha: {distribution_of_alpha}")
            logger.info(f"S:{S},equation_result: {equation_result}")
            logger.info(f"S:{S},trace_term: {trace_term}")
            
        if equation_result < min_equation_result:
            min_equation_result = equation_result
            min_distribution_of_alpha = distribution_of_alpha
            m_optimal = S
            min_trace_term = trace_term
    # sorted_equation_result_list = sorted(equation_result_list.items(), key=lambda item: item[1])
    # print(sorted_equation_result_list)
    #        [(3, tensor([[1396.1451]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>)), (2, tensor([[1396.4940]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>)), (1, tensor([[1396.8430]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>))]
    # min_equation_result = sorted_equation_result_list[0][1]
    logger.info(f"min_equation_result: {min_equation_result}")
    logger.info(f"min_distribution_of_alpha: {min_distribution_of_alpha}")
    logger.info(f"m_optimal:{m_optimal}")
    # -------------------------------------------------------------------------------------------
    optimal_m_multis = m_optimal * min_distribution_of_alpha

    result={}
    result["A"] = A
    result["min_distribution_of_alpha"] = min_distribution_of_alpha
    result["min_trace_term"] = min_trace_term
    result["optimal_m_multis"] = optimal_m_multis
    result["m_optimal"] = m_optimal
    result["distances_list"] = distances_list

    return result

from torch.autograd import Variable
def fisher_and_get_multis_optimal_m_cc(notnone_grads_idx, algorithm, train_loader,is_targets, src_tasks_num, in_splits_num, models_params, target_sample_size, device, logger, args, hparams):    
    # import pdb; pdb.set_trace()
    d_dimension = sum(p.numel() for i, p in enumerate(algorithm.parameters()) if i in notnone_grads_idx)
    target_params = [torch.cat([params[i].view(-1) for i in notnone_grads_idx]) for params, is_target in zip(models_params, is_targets) if is_target]
    source_params = [torch.cat([params[i].view(-1) for i in notnone_grads_idx]) for params, is_target in zip(models_params, is_targets) if not is_target]
    # 计算差值
    # import pdb; pdb.set_trace()
    distances_list = [cosine_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [manhattan_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [chebyshev_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [bray_curtis_distance(source_param, target_params[0]) for source_param in source_params ]
    distances_list += [euclidean_distance(source_param, target_params[0]) for source_param in source_params ]
    # logger.info(f"cosine_distances: {cosine_distances}")
    # logger.info(f"per_manhattan_distances: {per_manhattan_distances}")
    # logger.info(f"chebyshev_distances: {chebyshev_distances}")
    # logger.info(f"bray_curtis_distances: {bray_curtis_distances}")
    # logger.info(f"euclidean_distances: {euclidean_distances}")
    model_param_diffs = [source_param - target_params[0] for source_param in source_params ]
    del target_params, source_params

    distances_list += [torch.mean(model_param_diff) for model_param_diff in model_param_diffs]
    distances_list += [torch.std(model_param_diff) for model_param_diff in model_param_diffs]
    distances_list += [torch.mean(torch.pow(model_param_diff,2)) for model_param_diff in model_param_diffs]
    distances_list += [torch.std(torch.pow(model_param_diff,2)) for model_param_diff in model_param_diffs]

    # logger.info(f"ecmodl_per_sub_param_diffs: {ecmodl_per_sub_param_diffs}")
    # logger.info(f"ecmodl_per_pow2_param_diffs: {ecmodl_per_pow2_param_diffs}")
    # logger.info(f"ecmodl_per_sub_std_param_diffs: {ecmodl_per_sub_std_param_diffs}")
    # logger.info(f"ecmodl_per_pow2_std_param_diffs: {ecmodl_per_pow2_std_param_diffs}")

    model_param_diffs = torch.stack(model_param_diffs).double() # 变为 torch.Size([4, 11176512])

    distances_list += [torch.sum(model_param_diffs)]

    model_param_distn2 = (model_param_diffs.t()**2).mean(dim=0)
    logger.info(f"model_param_distn2: {model_param_distn2}")
    model_param_distqqt = model_param_diffs @ model_param_diffs.t()
    logger.info(f"model_param_distqqt: {model_param_distqqt}")

    A = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[0], dtype=torch.double).to(device) # 变为 torch.Size([4, 4])
    # tmp1 = torch.zeros(model_param_diffs.shape[0], 1).to(device)
    # tmp2 = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[1]).to(device)
    # tmp3 = torch.zeros(model_param_diffs.shape[0], model_param_diffs.shape[0]).to(device)

    algorithm.eval()
    for j, (x, y) in enumerate(train_loader):
        # import pdb; pdb.set_trace()
        step_start_time = time.time()
        # 每一步step只拿一个batch的数据来算！！
        minibatches= [(x.to(device), y.to(device))]

        update_start_time = time.time()
        notnone_grads, _ = algorithm.update_for_fisher(minibatches)
        del minibatches
        # 一个模型的一个batch的fisher_vector
        with torch.no_grad():
            fisher_info_vector = [g.double()/len(x)**(1/2) for g in notnone_grads]
            # import pdb; pdb.set_trace()

            layer_minmax_fisher_info_vector = []
            for fisher_value in fisher_info_vector:
                x_min = torch.min(fisher_value)
                x_max = torch.max(fisher_value)
                # 归一化到(0,1 )区间
                # normalized_fisher_value = (fisher_value - x_min) / (x_max - x_min)
                # 归一化到 [-1, 1] 区间
                normalized_fisher_value = 2 * (fisher_value - x_min) / (x_max - x_min) - 1
                # mean = torch.mean(fisher_value)
                # std = torch.std(fisher_value)
                # normalized_fisher_value = (fisher_value - mean) / std
                # normalized_fisher_value /= 500 # 0.999->1.000 0.7015
                # normalized_fisher_value /= 250 # 0.965->0.997 0.7014
                # normalized_fisher_value /= 100 # 0.812->0.9816 0.7026 | 0.7051513329
                # normalized_fisher_value /= 50 # 0.488->0.949 0.7026
                # normalized_fisher_value /= 30 # 0.1936->0.9126->0.6336->0.5037->0.4408 0.7007 | 0.7056667526
                # normalized_fisher_value /= 20 # 1.7940e-02 0.697
                # raw 10shot -1~1 0.1582->0.5036->0.3228->0.3539 0.7005 < 0.7012
                # normalized_fisher_value *= src_tasks_num
                layer_minmax_fisher_info_vector.append(normalized_fisher_value.double())
            # layer_minmax_fisher_info_vector= fisher_info_vector
            # 删除上面一行后再去掉中间注释则可以回原状态
            layer_minmax_fisher_info_vector_tensor = torch.cat([norm_p.view(-1,1) for norm_p in layer_minmax_fisher_info_vector]).double()

            # import pdb; pdb.set_trace()
            if j==0 or j==len(train_loader)-1:
                logger.info(f"batch_th: {j}, all_minmax_norm_fisher_vector: {layer_minmax_fisher_info_vector_tensor}")
            
            # logger.info(f"target_fisher_info_vector_mean: {torch.mean(torch.hstack(target_fisher_info_vector_list), dim=1, keepdim=True)}")
            # logger.info(f"target_fisher_info_vector_sum: {torch.sum(torch.hstack(target_fisher_info_vector_list), dim=1,keepdim=True)}")
            # import pdb; pdb.set_trace()
            temp_gtg = (layer_minmax_fisher_info_vector_tensor.t() @ layer_minmax_fisher_info_vector_tensor)/d_dimension
            # logger.info(f"target_fisher_info_vector_temp_gtg: {temp_gtg}")
        
            # import pdb; pdb.set_trace()
            # # fisher vector 为 torch.Size([11176512,1])
            # torch.cuda.empty_cache() 

            # torch.matmul(model_param_diffs, layer_minmax_fisher_info_vector_tensor,out=tmp1)
            # torch.matmul(tmp1, layer_minmax_fisher_info_vector_tensor.t(),out=tmp2)
            # torch.matmul(tmp2, model_param_diffs.t(),out=tmp3)
            # A.add_(tmp3) 
            # print("shape", model_param_diffs.shape, layer_minmax_fisher_info_vector_tensor.shape)
            A.add_(model_param_diffs @ layer_minmax_fisher_info_vector_tensor @ layer_minmax_fisher_info_vector_tensor.t() @ model_param_diffs.t()) # 变为 torch.Size([4, 11176512])
            # batch间平均, 除以batch个数（总而言之除以了样本数）
    A /= len(train_loader) 
    # cc: 加上d/N_i对角矩阵
    inv_N = torch.tensor([1/in_splits_num[i] for i in range(src_tasks_num)]).to(device)
    # logger.info(f"A: {A}")
    diag = torch.diag(inv_N) * model_param_diffs.shape[1]
    # logger.info(f"diag: {torch.diag(inv_N)} * {model_param_diffs.shape[1]}")
    # logger.info(f"diag: {diag}")
    A += diag
    logger.info(f"A: {A}")
    # target_fisher_info_expanded = target_fisher_info.unsqueeze(0).expand(model_param_diff_kdim.shape[1],model_param_diff_kdim.shape[1])  # 变为 [268650, 1]
    print(A.shape)
    # 解决优化问题
    A= A.double()

    # ------------------------------------Compute multis_optimal S--------------------------------
    alpha, t = solve_quadratic_problem_cc(A)
    t /= model_param_diffs.shape[1]
    s = 1/t
    l = torch.tensor(alpha).to(device)*s*inv_N
    logger.info(f"alpha: {alpha}")
    logger.info(f"l: {l}")
    logger.info(f"s: {s}")
    logger.info(f"t: {t}")
    # min_equation_result = torch.as_tensor(float('inf')).to(device)
    # min_distribution_of_alpha = torch.zeros(1, src_tasks_num).to(device)
    # m_optimal = -1
    # min_trace_term = -1
    # n0 = target_sample_size
    # d = model_param_diffs.shape[1]
    # src_in_splits_num = [value for value, is_target in zip(in_splits_num, is_targets) if not is_target]
    # all_in_=sum(src_in_splits_num)
    # # import pdb; pdb.set_trace()
    # for S in [1] + list(range(round((all_in_)/1000), all_in_ + 1, round((all_in_)/1000))):
    #     alpha_upbound = np.zeros(src_tasks_num)
    #     # import pdb; pdb.set_trace()
    #     for i in range(src_tasks_num):
    #         if S<=src_in_splits_num[i]:
    #             alpha_upbound[i] = 1
    #         else:
    #             alpha_upbound[i] = src_in_splits_num[i]/S
    #     # import pdb; pdb.set_trace()
    #     distribution_of_alpha = torch.as_tensor(solve_quadratic_problem(A,alpha_upbound), dtype= torch.double).to(device)
    #     # distribution_of_alpha = distribution_of_alpha/1.2
    #     trace_term = distribution_of_alpha.view(1, -1) @ A @ distribution_of_alpha.view(-1, 1)
    #     equation_result = (1/(n0+S) + (S**2 * trace_term)/(d*(n0+S)**2)) * d/2
    #     if S in [1, all_in_ /2 , all_in_]:
    #         logger.info(f"S:{S},distribution_of_alpha: {distribution_of_alpha}")
    #         logger.info(f"S:{S},equation_result: {equation_result}")
    #         logger.info(f"S:{S},trace_term: {trace_term}")
            
    #     if equation_result < min_equation_result:
    #         min_equation_result = equation_result
    #         min_distribution_of_alpha = distribution_of_alpha
    #         m_optimal = S
    #         min_trace_term = trace_term
    # sorted_equation_result_list = sorted(equation_result_list.items(), key=lambda item: item[1])
    # print(sorted_equation_result_list)
    #        [(3, tensor([[1396.1451]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>)), (2, tensor([[1396.4940]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>)), (1, tensor([[1396.8430]], device='cuda:0', dtype=torch.float64,
    #        grad_fn=<DivBackward0>))]
    # min_equation_result = sorted_equation_result_list[0][1]
    # logger.info(f"min_equation_result: {min_equation_result}")
    # logger.info(f"min_distribution_of_alpha: {min_distribution_of_alpha}")
    # logger.info(f"m_optimal:{m_optimal}")
    # -------------------------------------------------------------------------------------------
    # optimal_m_multis = m_optimal * min_distribution_of_alpha

    result={}
    result["A"] = A
    result['l'] = l
    # result["min_distribution_of_alpha"] = min_distribution_of_alpha
    # result["min_trace_term"] = min_trace_term
    # result["optimal_m_multis"] = optimal_m_multis
    # result["m_optimal"] = m_optimal
    result["distances_list"] = distances_list

    return result

def manual_deepcopy_tensors(tensor_list):
    return [tensor.clone().detach() for tensor in tensor_list]

from collections import defaultdict
import random
import math

def get_trainset_and_evalset_ratioway(dataset, needed_dataset_numorratio, perclass, env, args, logger):
    class_to_samples = defaultdict(list)
    for idx, (path, label) in enumerate(dataset.samples):
        # defaultdict(<class 'list'>, {0: [('/data/tmpuser/dataset/domain_net/clipart/The_Eiffel_Tower/clipart_309_000001.jpg', 0, 0),\
#                                   ('/data/tmpuser/dataset/domain_net/clipart/The_Eiffel_Tower/clipart_309_000002.jpg', 0, 1),\
#                                       ('/data/tmpuser/dataset/domain_net/clipart/The_Eiffel_Tower/clipart_309_000003.jpg', 0, 2)]})
        class_to_samples[label].append((path, label, idx, env))

    train_samples = []
    eval_samples = []
    classwise_all_size = {}
    classwise_train_size = {}
    for label, samples in class_to_samples.items():
        classwise_all_size[label] = len(samples)
        samples = sorted(samples, key=lambda x: x[2])
        sample_eval_size = int(args.holdout_fraction * len(samples))
        sample_train_size = len(samples) - sample_eval_size
        classwise_train_size[label] = sample_train_size

        train_samples.extend(samples[:sample_train_size])
        eval_samples.extend(samples[sample_train_size:])

        # logger.info(f"env id: {env}, Class: {label} has {len(samples)} samples, split into {len(samples[:sample_train_size])} train all and {len(samples[sample_train_size:])} eval samples")
    
    # import pdb; pdb.set_trace()
    limited_train_samples = []
    class_to_train_samples = defaultdict(list)
    for path, label, idx, env in train_samples:
        class_to_train_samples[label].append((path, label, idx, env))

    # import pdb; pdb.set_trace()
    # all 跟 none 和 addm 第二步走这里
    if (perclass is not None) and (needed_dataset_numorratio is not None):
        if needed_dataset_numorratio % 1 == 0:
            needed_ratio = needed_dataset_numorratio / len(train_samples)
        else:
            needed_ratio = needed_dataset_numorratio

        for label, samples in class_to_train_samples.items():
            ## 注意其下sorted为结束了res18就才加了！！
            samples = sorted(samples, key=lambda x: x[2])
            selected_samples = random.sample(samples, min(round(len(samples) * needed_ratio), perclass))
            limited_train_samples.extend(selected_samples)
            # logger.info(f"ratio limited env id: {env}, Class: {label} used {len(selected_samples)} samples")
    
    # tar本走这里(或者pre时)
    elif (perclass is not None) and (needed_dataset_numorratio is None):
        # 基本就是每一类别里边取相应个数的样本
        for label, samples in class_to_train_samples.items():
            samples = sorted(samples, key=lambda x: x[2])
            tar_selected_samples = random.sample(samples, min(len(samples), perclass))
            limited_train_samples.extend(tar_selected_samples)       
            # logger.info(f"perclass limited env id: {env}, Class: {label} used {len(tar_selected_samples)} samples")
    
    # # add_m 走这里
    # if needed_dataset_numorratio is not None and perclass is None:

    #     if needed_dataset_numorratio % 1 == 0:
    #         needed_ratio = needed_dataset_numorratio / len(train_samples)
    #     else:
    #         needed_ratio = needed_dataset_numorratio

    #     for label, samples in class_to_train_samples.items():
    #         ## 注意其下sorted为结束了res18就才加了！！
    #         samples = sorted(samples, key=lambda x: x[2])
    #         selected_samples = random.sample(samples, round(len(samples) * needed_ratio))
    #         limited_train_samples.extend(selected_samples)
    #         logger.info(f"ratio limited env id: {env}, Class: {label} used {len(selected_samples)} samples")
    # import pdb; pdb.set_trace()
    else:
        raise ValueError("No valid way to get the limited train samples")
    
    return train_samples, eval_samples, limited_train_samples, classwise_all_size, classwise_train_size

# 函数：计算图片的哈希值
def get_image_hash(image):
    # 假设图片是一个torch.Tensor，转成numpy后再计算哈希值
    return hashlib.md5(image.cpu().numpy().tobytes()).hexdigest()

import concurrent.futures
from PIL import Image

def load_image(path_target):
    """加载单张图片"""
    path, target = path_target
    image = Image.open(path).convert('RGB')  # 打开图片并转为 RGB 模式
    # image = torch.as_tensor(np.array(image))  # 转为张量
    return image, target

def load_image_as_bytes(path_target):
    """加载单张图片的字节流"""
    path, target = path_target
    with open(path, 'rb') as f:  # 以二进制方式打开文件
        image_bytes = f.read()  # 读取文件为字节流
    return image_bytes, target

# 使用多线程读取图片
def preload_images_multithread(samples):
    preloaded_samples = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
        # 提交多线程任务
        results = executor.map(load_image_as_bytes, samples)
        for result in results:
            preloaded_samples.append(result)
    return preloaded_samples

import logging
import os
import time

import numpy as np
import torch
import torch as tc
def initLogging(logFilename):
    """Init for logging"""
    logger = logging.getLogger("")

    if not logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="[%(asctime)s-%(levelname)s] %(message)s",
            datefmt="%y-%m-%d %H:%M:%S",
            filename=logFilename,
            filemode="w",
        )
        console = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s-%(levelname)s] %(message)s")
        console.setFormatter(formatter)
        logger.addHandler(console)

def init():
    taskfolder = f"./results/"
    if not os.path.exists(taskfolder):
        os.makedirs(taskfolder)
    datafmt = time.strftime("%Y%m%d_%H%M%S")

    log_dir = f"{taskfolder}/{datafmt}.log"
    initLogging(log_dir)
    ckpt_path = f"{taskfolder}/{datafmt}.pt"
    return ckpt_path


def save(result, net, ckpt_path):
    # Save best model
    
    torch.save(net.state_dict(), ckpt_path.replace(".pt", "_last.pt"))

    logging.info(f"BEST : {result.best_result:.3f}, EPOCH: {(result.best_epoch):3}")
    return

class ResultCLS:
    def __init__(self, num_cls) -> None:
        self.epoch = 1
        self.best_epoch = 0
        self.best_val_result = 0.0
        self.test_acc = 0.0
        self.test_auc = 0.0
        self.test_f1 = 0.0
        self.test_sen = 0.0
        self.test_spe = 0.0
        self.test_pre = 0.0
        self.num_cls = num_cls

        return

    def eval(self, label, pred):
        self.pred.append(pred)
        self.true.append(label)
        return

    def init(self):
        self.st = time.time()
        self.pred = []
        self.true = []
        return

    @torch.no_grad()
    def stastic(self):
        num_cls = self.num_cls

        pred = torch.cat(self.pred, dim=0)
        true = torch.cat(self.true, dim=0)

        probe = torch.softmax(pred, dim=1).cpu().detach().numpy()
        true_one_hot = get_one_hot(true, num_cls).cpu().detach().numpy()
        true = true.cpu().detach().numpy()
        pred = torch.argmax(pred, dim=1).cpu().detach().numpy()

        self.acc = accuracy_score(true, pred)
        self.sen = sensitivity_score(true, pred, average="macro")
        self.spe = specificity_score(true, pred, average="macro")
        self.pre = precision_score(true, pred, average="macro")
        self.f1 = f1_score(true, pred, average="macro")
        self.auc = roc_auc_score(true_one_hot, probe, average="macro")
        self.cm = confusion_matrix(true, pred)
        self.time = np.round(time.time() - self.st, 1)

        self.pars = [self.acc, self.sen, self.spe, self.pre, self.f1, self.auc]
        return

    

    def print(self, epoch: int, datatype='test'):
        self.stastic()
        titles = ["dataset", "ACC", "SEN", "SPE", "PRE", "F1", "AUC"]
        items = [datatype.upper()] + self.pars
        forma_1 = "\n|{:^8}" + "|{:^5}" * (len(titles) - 1) + "|"
        forma_2 = "\n|{:^8}" + "|{:^.3f}" * (len(titles) - 1) + "|"
        # logging.info(f"ACC: {self.pars[1]:.3f}, TIME: {self.time:.1f}s")
        logging.info(f"ACC: {self.pars[0]:.3f}, TIME: {self.time:.1f}s")
        logging.info((forma_1 + forma_2).format(*titles, *items))
        logging.debug(f"\n{self.cm}")
        self.epoch = epoch

        if datatype == 'test':
            self.test_acc=self.acc
            self.test_auc=self.auc
            self.test_f1=self.f1
            self.test_sen=self.sen
            self.test_spe=self.spe
            self.test_pre=self.pre
            return

        if datatype == 'val' and self.auc > self.best_val_result:
            self.best_epoch = epoch
            self.best_val_result = self.auc
        return

def count_gradparameters_num(model):
    all_params = [p for n, p in model.named_parameters()]
    names = [n for n, p in model.named_parameters()]
    model_grads = [p.grad for p in all_params]

    trainable_layers = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_layers.append(name)

    notnone_grads_idx = []
    notnone_grads = []
    notnone_grads_names = []
    # 检查 model_grads 中是否包含 None 类型的数值，并使用 logger 记录
    # import pdb; pdb.set_trace()
    for i ,grad in enumerate(model_grads):
        if grad is not None:
            notnone_grads_idx.append(i)
            notnone_grads.append(grad)
            notnone_grads_names.append(names[i])

    
    return len(notnone_grads_idx), trainable_layers, notnone_grads_names, notnone_grads_idx, notnone_grads