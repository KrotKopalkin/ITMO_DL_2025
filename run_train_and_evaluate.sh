#!/bin/bash
nohup venv/bin/python3 scripts/train_and_evaluate.py \
    --data_folder data/folds/fold_1 \
    --model_path models/best_model.pth \
    --plot_path plots/metrics_plot.png \
    --batch_size 256 \
    --num_epochs 5000 \
    --learning_rate 0.0005 \
    --hidden_size 256 \
    --num_layers 3 \
    --eval_every 5 > train_and_evaluate.log 2>&1 &
