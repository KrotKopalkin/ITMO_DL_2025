import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
import sys

# sys.path.append(os.path.abspath("../../"))
# Импорты из наших модулей
from src.data.datasets import HotelReviewDataModule
from src.models.models import CNNClassifier, LSTMClassifier
from src.data.preprocessors import TextTokenizer

# Настройки
DATA_PATH = './data/tripadvisor_hotel_reviews.csv'
BATCH_SIZE = 64
MAX_EPOCHS = 25
SEED = 42

def train_model(model_class, model_name, vocab_size, dm, kernel_size = None, hidden_dim = None):
    """
    Универсальная функция для обучения модели.
    """
    print(f"\n{'='*20}")
    print(f"Запуск обучения: {model_name}")
    print(f"{'='*20}")

    # Инициализация модели
    if kernel_size is not None:
        model = model_class(vocab_size=vocab_size, kernel_size = kernel_size)

    elif hidden_dim is not None:
        model = model_class(vocab_size=vocab_size, hidden_dim=hidden_dim)
    else:
        model = model_class(vocab_size=vocab_size)
    # Колбэки уникальны для каждого прогона (чтобы файлы не перезатерлись)
    checkpoint_callback = ModelCheckpoint(
        monitor="val_f1", 
        filename=f"best-{model_name}-{{epoch}}-{{val_f1:.2f}}", 
        save_top_k=1, 
        mode="max"
    )

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto",
        devices=1,
        callbacks=[
            EarlyStopping(monitor="val_f1", mode="max", patience=5, verbose=True),
            checkpoint_callback
        ],
        log_every_n_steps=10
    )

    # Обучение
    trainer.fit(model, dm)

    # Тест
    print(f"\nРезультаты {model_name} на тестовой выборке:")
    trainer.test(model, dm)

def main():
    pl.seed_everything(SEED)
    
    if not os.path.exists(DATA_PATH):
        print(f"Ошибка: Файл {DATA_PATH} не найден.")
        return

    # 1. Подготовка данных (общая для всех моделей)
    print("--- Подготовка данных ---")
    dm = HotelReviewDataModule(DATA_PATH, batch_size=BATCH_SIZE)
    dm.setup()
    
    vocab_size = len(dm.tokenizer.vocab)
    print(f"Размер словаря: {vocab_size}")

    # 2. Обучение CNN
    train_model(CNNClassifier, "CNN", vocab_size, dm)

    # 3. Обучение LSTM
    train_model(LSTMClassifier, "LSTM", vocab_size, dm)


if __name__ == "__main__":
    main()