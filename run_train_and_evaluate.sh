#!/bin/bash
nohup python3 scripts/train_and_evaluate.py \
    --data_folder data/folds/fold_2 \
    --model_path models/best_model.pth \
    --plot_path plots/metrics_plot.png \
    --model_name MLPWithBNDropout \
    --batch_size 1024 \
    --num_epochs 5000 \
    --learning_rate 5e-5 \
    --hidden_size 128 \
    --num_layers 6 \
    --dropout_rate 0.1 \
    --eval_every 5 > train_and_evaluate.log 2>&1 &
