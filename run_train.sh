#!/bin/bash
nohup python3 scripts/train.py \
    --data_folder data/folds/fold_2 \
    --model_path models/best_model.pth \
    --model_name MLPWithBNDropout \
    --batch_size 64 \
    --num_epochs 20 \
    --learning_rate 0.0005 \
    --hidden_size 128 \
    --num_layers 3 \
    --dropout_rate 0.5 > train.log 2>&1 &
