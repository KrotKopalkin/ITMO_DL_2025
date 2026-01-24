import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from libauc.losses import AUCMLoss
from libauc.optimizers import PESG
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import numpy as np
import random
import pandas as pd



# -------------------------------------------------------------------
# 1. КАСТОМНЫЙ TRAINER (СЕРДЦЕ РЕШЕНИЯ)
# -------------------------------------------------------------------
class AucTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Инициализируем наш спец-лосс
        # Можно передать imratio, если есть сильный дисбаланс
        self.auc_loss_fn = AUCMLoss() 
    
    def create_optimizer(self):
        """
        Переопределяем создание оптимизатора.
        Вместо AdamW подсовываем PESG из LibAUC.
        """
        if self.optimizer is None:
            self.optimizer = PESG(
                self.model.parameters(), 
                loss_fn=self.auc_loss_fn, # Важно: PESG должен знать про лосс
                lr=self.args.learning_rate, 
                momentum=0.9,
                margin=1.0,
                epoch_decay=0.003,
                weight_decay=self.args.weight_decay
            )
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Переопределяем логику вычисления ошибки.
        Вместо CrossEntropy используем AUCMLoss.
        """
        labels = inputs.get("labels")
        # Стандартный forward pass
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # Берем вероятность класса 1 (токсичность) через сигмоиду
        # Модель выдает [batch, 2], нам нужен столбец 1
        y_pred = torch.sigmoid(logits[:, 1])
        
        # Считаем лосс
        loss = self.auc_loss_fn(y_pred, labels)
        
        return (loss, outputs) if return_outputs else loss

# -------------------------------------------------------------------
# 2. ПОДГОТОВКА ДАННЫХ (ОСТАЕТСЯ ПРЕЖНЕЙ)
# -------------------------------------------------------------------
MODEL_NAME = "s-nlp/russian_toxicity_classifier"

def compute_metrics(eval_pred):
    """Функция для подсчета метрик во время eval"""
    logits, labels = eval_pred
    # Превращаем логиты в вероятности
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1)[:, 1]
    try:
        auc = roc_auc_score(labels, probs)
    except:
        auc = 0.5
    return {"roc_auc": auc}

class SimpleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=128)
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

# # Генерация данных (заглушка)
# print("Подготовка данных...")
# texts = ["Хороший текст"] * 900 + ["Плохой текст"] * 100
# labels = [0] * 900 + [1] * 100
# train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2, stratify=labels)
train = pd.read_csv("/home/stork/ITMO_DL_2025_git/data/bert_data/v1/train.csv")
train_texts = train["text"].tolist()
train_labels = train["score"].tolist()

val = pd.read_csv("/home/stork/ITMO_DL_2025_git/data/bert_data/v1/test.csv")
val_texts = val["text"].tolist()
val_labels = val["score"].tolist()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
train_dataset = SimpleDataset(train_texts, train_labels, tokenizer)
val_dataset = SimpleDataset(val_texts, val_labels, tokenizer)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

# -------------------------------------------------------------------
# 3. ЗАПУСК (ТЕПЕРЬ ВСЁ КРАСИВО)
# -------------------------------------------------------------------
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=10 ,
    per_device_train_batch_size=32,  # LibAUC любит 32+, если память позволяет
    per_device_eval_batch_size=32,
    learning_rate=1e-5,
    weight_decay=1e-4,
    logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch",     # Валидация каждую эпоху
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="roc_auc", # Сохраняем лучшую модель именно по AUC
    remove_unused_columns=False,     # Важно для кастомных датасетов иногда
)

# Используем наш AucTrainer вместо обычного Trainer
trainer = AucTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

print("Запуск обучения через AucTrainer...")
trainer.train()

# Результаты
print(trainer.evaluate())