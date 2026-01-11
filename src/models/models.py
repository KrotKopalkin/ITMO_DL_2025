import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchmetrics.classification import F1Score

class BaseSentimentModel(pl.LightningModule):
    """Базовый класс с общей логикой шагов обучения."""
    def __init__(self, learning_rate=1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.criterion = nn.CrossEntropyLoss()
        self.f1 = F1Score(task="multiclass", num_classes=5, average="weighted")
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)
        
    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log('train_loss', loss, prog_bar=True)
        return loss
        
    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        f1 = self.f1(preds, y)
        self.log('val_loss', loss, prog_bar=True)
        self.log('val_acc', acc, prog_bar=True)
        self.log('val_f1', f1, prog_bar=True)
        return loss
        
    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()
        self.log('test_acc', acc)
        f1 = self.f1(preds, y)
        self.log('test_f1', f1, prog_bar=True)
        return acc

class CNNClassifier(BaseSentimentModel):
    """
    Сверточная сеть (CNN) для классификации текста.
    """
    def __init__(self, vocab_size, embedding_dim=256, num_classes=5, learning_rate=1e-3, kernel_size = 5):
        super().__init__(learning_rate)
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Свертка: ищем паттерны из 5-х слов
        self.conv1 = nn.Conv1d(in_channels=embedding_dim, out_channels=256, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        
        # Max Pooling выбирает самый сильный сигнал (признак) со всего текста
        self.pool = nn.AdaptiveMaxPool1d(1) 
        
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # x: (Batch, Seq_Len)
        x = self.embedding(x) # (Batch, Seq_Len, Embed)
        
        # Permute для Conv1d: (Batch, Embed, Seq_Len)
        x = x.permute(0, 2, 1)
        
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x).squeeze(-1) # (Batch, 128)
        
        x = self.fc(x)
        return x

class LSTMClassifier(BaseSentimentModel):
    """
    Рекуррентная сеть (LSTM).
    """
    def __init__(self, vocab_size, embedding_dim=256, hidden_dim=128, num_classes=5, learning_rate=1e-3):
        super().__init__(learning_rate=learning_rate)
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM слой
        # batch_first=True: входные данные имеют размерность (Batch, Seq, Feature)
        # dropout=0.2: регуляризация между слоями LSTM (если num_layers > 1)
        self.lstm = nn.LSTM(input_size=embedding_dim, 
                            hidden_size=hidden_dim, 
                            num_layers=2, 
                            batch_first=True, 
                            dropout=0.2)
        
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x):
        x = self.embedding(x) # (Batch, Seq, Embed)
        
        # LSTM возвращает output (для каждого шага) и (h_n, c_n) (скрытые состояния)
        # h_n shape: (num_layers, batch, hidden_dim)
        _, (h_n, _) = self.lstm(x)
        
        # Берем скрытое состояние последнего слоя (h_n[-1])
        # Это вектор, вобравший в себя контекст всей последовательности
        last_hidden = h_n[-1] 
        
        x = self.fc(last_hidden)
        return x
