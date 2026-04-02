# UOWQ

## Introduction

This repository contains the official implementation for UOWQ (Unified Optimization of Weights and Quantities), a multi-source transfer learning framework that jointly optimizes:

1. How many source samples to transfer from each source domain, and
2. How much each source domain should be weighted during target training.

## Quick Start

Prepare datasets under one root directory, for example:

```text
<DATA_ROOT>/domain_net
<DATA_ROOT>/office_home
```

Use the two official training scripts:

```bash
# DomainNet setting
bash domainbed/scripts/hyperparameters_12_13_scratch_dynamic_formu_vit_fea_cc.sh

# Office-Home setting
bash domainbed/scripts/hyperparameters_12_13_scratch_dynamic_formu_vit_fea_officehome_cc.sh
```

These scripts already contain the full training/evaluation pipeline used in this project.

## Reproduce

Pretrained checkpoints for all domains are publicly available at [Checkpoint](https://drive.google.com/file/d/1k6rW9Oyg_l93sFsLByCFfCjI2l8Fnwlc/view?usp=drive_link).

## Acknowledgement

This project is built on top of [DomainBed](https://github.com/facebookresearch/DomainBed) and reuses parts of its infrastructure.
We sincerely thank the DomainBed authors and contributors for their open-source efforts.

## Citation

If you find this repository useful, please cite the corresponding paper:

```bibtex
TODO
```