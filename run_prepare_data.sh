#!/bin/bash
nohup venv/bin/python3 scripts/prepare_data.py \
    --data_path data/cybersequrity.csv \
    --output_folder data/folds/fold_1 \
    --test_size 0.2 \
    --val_size 0.2 \
    --random_state 42 > prepare_data.log 2>&1 &
