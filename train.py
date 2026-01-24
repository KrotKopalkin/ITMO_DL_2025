import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# 1. КОНФИГУРАЦИЯ
MODEL_NAME = "1"
TRAIN_FILE = "/home/stork/ITMO_DL_2025_git/data/bert_data/v1/train.csv"
TEST_FILE = "/home/stork/ITMO_DL_2025_git/data/bert_data/v1/test.csv"
OUTPUT_DIR = "./toxicity_model_result_e5"

def main():
    # 2. ЗАГРУЗКА ДАННЫХ
    data_files = {"train": TRAIN_FILE, "test": TEST_FILE}
    dataset = load_dataset("csv", data_files=data_files)

    # 3. ПОДГОТОВКА ТОКЕНИЗАТОРА
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess_function(examples):
        tokenized = tokenizer(examples["text"], truncation=True, max_length=512)
        
        # ВАЖНО для BCEWithLogitsLoss:
        # 1. Метки должны быть float.
        # 2. Форма должна быть [batch_size, num_labels], т.е. [[1.0], [0.0], ...].
        # Поэтому оборачиваем каждое число в список и приводим к float.
        tokenized["labels"] = [[float(score)] for score in examples["score"]]
        return tokenized

    # Токенизируем текст и сразу создаем правильные labels
    tokenized_datasets = dataset.map(preprocess_function, batched=True)

    # Удаляем старые колонки (score мы уже превратили в labels внутри map)
    tokenized_datasets = tokenized_datasets.remove_columns(["text", "score"])
    
    # Устанавливаем формат torch
    tokenized_datasets.set_format("torch")

    # 4. ЗАГРУЗКА МОДЕЛИ
    # num_labels=1: теперь у нас один выходной нейрон
    # problem_type="multi_label_classification": это заставляет HF использовать BCEWithLogitsLoss
    # ignore_mismatched_sizes=True: разрешает заменить голову классификатора (с 2 нейронов на 1)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=1, 
        problem_type="multi_label_classification",
        ignore_mismatched_sizes=True
    )

    # 5. МЕТРИКИ (ОБНОВЛЕНО ПОД BCE)
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        # logits и labels имеют форму (N, 1)
        
        # 1. Применяем Sigmoid (так как у нас один логит)
        # формула: 1 / (1 + exp(-x))
        probs = 1 / (1 + np.exp(-logits))
        
        # Уплощаем массивы до (N,) для sklearn метрик
        probs_flat = probs.flatten()
        labels_flat = labels.flatten()
        
        # Порог 0.5 для принятия решения
        predictions = (probs_flat > 0.5).astype(int)
        
        # Приводим метки к int для корректного подсчета accuracy (они были float для loss)
        labels_int = labels_flat.astype(int)
        
        acc = accuracy_score(labels_int, predictions)
        f1 = f1_score(labels_int, predictions, average="weighted")
        
        try:
            roc_auc = roc_auc_score(labels_int, probs_flat)
        except ValueError:
            roc_auc = 0.0
        
        return {
            "accuracy": acc,
            "f1": f1,
            "roc_auc": roc_auc
        }

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 6. ПАРАМЕТРЫ ОБУЧЕНИЯ
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=5e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=16,
        num_train_epochs=10,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="roc_auc", 
        greater_is_better=True,          
        push_to_hub=False,
        report_to="none"
    )

    # 7. ИНИЦИАЛИЗАЦИЯ TRAINER
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 8. ЗАПУСК ОБУЧЕНИЯ
    print("Начинаем обучение...")
    trainer.train()

    # 9. ОЦЕНКА И СОХРАНЕНИЕ
    print("Оценка на тестовой выборке:")
    eval_results = trainer.evaluate()
    print(eval_results)

    print(f"Сохранение модели в {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Готово!")

if __name__ == "__main__":
    main()