#!/bin/sh

data_root_dir=*****####*******
checkpoint_path=*****####*******
echo "training from scratch via main.py"

for arch in "HGAT"; do
  for mask_value in 0.0 ; do
    for i in 0 1 2 3 4 5 6 7 8 9;  do
      CUDA_LAUNCH_BLOCKING=1 python ../main.py \
        --dataset BRCA \
        --split_dir ../splits/BRCA/task_3_prognosis_MIX_Resection_100 \
        --fold ${i} \
        --train_data train \
        --preload \
        --n_classes 4 \
        --loss nll_surv \
        --Num_hyperedge 20 \
        --effective_bs 1 \
        --epochs 50 \
        --arch ${arch} \
        --patience 10 \
        --device 0 \
        --just_test True \
        --test_cohort PC6 \
        --mask_value ${mask_value} \
        --checkpoint_path ../interpre_results_new/${arch}/BRCA_external/Fold_${i}_internal_0.0/model_CI_best.pth.tar \
        --task task_3_prognosis \
        --data_root_dir ${data_root_dir} \
        --save_model \
        --exist_ok \
    # --picked_method loss \
    done
  done

done
