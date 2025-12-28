# Hyperparameters and configuration

# 1. Зафиксируем random_state для воспроизводимости
SEED = 42

# Data
DATA_DIR = "./data"
BATCH_SIZE = 256
NUM_WORKERS = 4

# Model
LEARNING_RATE = 1e-3

# Trainer
MAX_EPOCHS = 20
PATIENCE = 5
