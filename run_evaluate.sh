#!/bin/bash
nohup python3 scripts/evaluate.py \
    --data_folder data/folds/fold_2 \
    --model_path models/best_model.pth \
    --model_name MLPWithBNDropout \
    --batch_size 64 \
    --hidden_size 128 \
    --num_layers 6 \
    --dropout_rate 0.5 \
    > evaluate.log 2>&1 &
