import torch
from torch import nn
import pytorch_lightning as pl
from torchmetrics import F1Score, AUROC
import torch.nn.functional as F

class FashionMNISTModel(pl.LightningModule):
    """
    Модель для классификации изображений FashionMNIST.
    """
    def __init__(self, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate

        # Архитектура модели: простая сверточная сеть
        # Выбрана как достаточно легковесная и эффективная для классификации изображений
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

        # Метрики
        self.f1 = F1Score(task="multiclass", num_classes=10)
        self.auroc = AUROC(task="multiclass", num_classes=10)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        f1_score = self.f1(preds, y)
        
        # AUROC требует вероятности
        probs = F.softmax(logits, dim=1)
        auroc_score = self.auroc(probs, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True)
        self.log("val_f1", f1_score, on_step=False, on_epoch=True)
        self.log("val_auroc", auroc_score, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        preds = torch.argmax(logits, dim=1)
        
        f1_score = self.f1(preds, y)

        probs = F.softmax(logits, dim=1)
        auroc_score = self.auroc(probs, y)

        self.log("test_loss", loss, on_step=False, on_epoch=True)
        self.log("test_f1", f1_score, on_step=False, on_epoch=True)
        self.log("test_auroc", auroc_score, on_step=False, on_epoch=True)

    def configure_optimizers(self):
        # Оптимизатор Adam - хороший выбор по умолчанию
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        
        # Планировщик для уменьшения learning rate при выходе на плато
        # Помогает модели точнее настроиться в конце обучения
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
