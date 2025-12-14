#!/bin/bash
nohup venv/bin/python3 scripts/train.py \
    --data_path data/cybersequrity.csv \
    --model_path models/best_model.pth \
    --batch_size 64 \
    --num_epochs 20 \
    --learning_rate 0.0005 \
    --hidden_size 256 > train.log 2>&1 &
