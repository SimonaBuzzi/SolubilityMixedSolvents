#!/usr/bin/env bash
# Pretraining and fine-tuning runs of the ablation, one after the other on one GPU. Finished runs are skipped.
#   bash run_ablation.sh 0
# Before running: build_pretrain_data.py, and the ln gamma networks in ../runs/pretrain/gammaQM/seed<k>/model.pt
# (Weights/Chemprop_gamma_pretrain/pretrained/model_<k>.pt).
GPU=${1:-0}
PY=${PY:-python}
cd "$(dirname "$0")"

for seed in 0 1 2 3 4; do
  for arm in GH all; do
    $PY pretrain_multitask.py --arm $arm --seed $seed --gpu $GPU
  done
done

for split in random segmented; do
  for init in scratch gammaQM mtl_GH mtl_all; do
    for seed in 0 1 2 3 4; do
      $PY run_finetune.py --split $split --init $init --seed $seed --gpu $GPU
    done
  done
done
