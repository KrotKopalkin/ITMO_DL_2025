#!/bin/bash
nohup venv/bin/python3 scripts/evaluate.py \
    --data_folder data/folds/fold_1 \
    --model_path models/best_model.pth \
    --batch_size 64 \
    --hidden_size 256 \
    --num_layers 3 \
    > evaluate.log 2>&1 &
