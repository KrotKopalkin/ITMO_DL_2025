import pytorch_lightning as pl
from src.data import FashionMNISTDataModule
from src.model import FashionMNISTModel
import src.config as config

def main():
    # 1. Зафиксируем random_state для воспроизводимости
    pl.seed_everything(config.SEED)

    # --- DataModule ---
    dm = FashionMNISTDataModule(
        data_dir=config.DATA_DIR,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )

    # --- Model ---
    model = FashionMNISTModel(learning_rate=config.LEARNING_RATE)

    # --- Callbacks ---
    # EarlyStopping для предотвращения переобучения
    early_stop_callback = pl.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.PATIENCE,
        verbose=False,
        mode="min"
    )
    
    # --- Logger ---
    # TensorBoard для визуализации логов
    logger = pl.loggers.TensorBoardLogger("tb_logs", name="fashion_mnist")

    # --- Trainer ---
    trainer = pl.Trainer(
        max_epochs=config.MAX_EPOCHS,
        logger=logger,
        callbacks=[early_stop_callback],
        accelerator="auto" # Использует GPU, если доступен
    )

    # --- Training ---
    trainer.fit(model, dm)

    # --- Testing ---
    trainer.test(datamodule=dm)
    
    print("Обучение и тестирование завершены.")
    print("Для просмотра результатов обучения, используйте команду:")
    print("tensorboard --logdir tb_logs/")

if __name__ == '__main__':
    main()
