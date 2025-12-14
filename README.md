# ITMO Deep Learning Course - Homework 1

This repository contains the solution for the first homework of the ITMO Deep Learning course.

## Project Structure

```
ITMO_DL_2025/
|
├── data/
│   └── cybersequrity.csv
|
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   ├── abstract_dataset.py
│   │   └── base_dataset.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── abstract_model.py
│   │   └── base_mlp.py
│   │
│   ├── training/
│   │   ├── __init__.py
│   │   ├── abstract_trainer.py
│   │   └── base_trainer.py
│   │
│   └── utils/
│       └── __init__.py
|
├── notebooks/
│   └── hw_1_eda_and_baseline.ipynb
|
├── scripts/
│   ├── __init__.py
│   ├── train.py
│   └── evaluate.py
|
├── .gitignore
└── README.md
```

## How to run

1.  Install dependencies: `pip install -r requirements.txt` (You will need to create this file)
2.  Run training: `python scripts/train.py`
3.  Run evaluation: `python scripts/evaluate.py`
