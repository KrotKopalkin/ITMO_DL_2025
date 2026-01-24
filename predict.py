import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

# КОНФИГУРАЦИЯ
MODEL_PATH = "/home/stork/ITMO_DL_2025_git/results/checkpoint-24066"  # Папка с обученной моделью
BASE_MODEL = "intfloat/multilingual-e5-small"
INPUT_FILE = "/home/stork/ITMO_DL_2025_git/data/test.csv"                 # Входной файл (должна быть колонка 'text')
OUTPUT_FILE = "submission.csv"          # Выходной файл с вероятностями
BATCH_SIZE = 32                         # Размер батча (уменьши, если GPU не хватает памяти)

def load_model(model_path):
    print(f"Загрузка модели из {model_path}...")
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
        except TypeError:
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
        
        # Автоматический выбор устройства (GPU или CPU)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        
        print(f"Модель загружена. Используется устройство: {device}")
        return tokenizer, model, device
    except OSError:
        print(f"Ошибка: Не удалось найти модель в '{model_path}'.")
        print("Сначала запустите скрипт обучения (train_toxicity.py).")
        exit(1)

def predict_batch(texts, tokenizer, model, device, batch_size=32):
    """
    Прогоняет тексты через модель батчами для ускорения.
    Возвращает список вероятностей.
    """
    all_probs = []
    
    # tqdm показывает прогресс-бар в консоли
    for i in tqdm(range(0, len(texts), batch_size), desc="Предсказание"):
        batch_texts = texts[i : i + batch_size]
        
        # Токенизация
        inputs = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=512
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits[:, 1]
            # Превращаем логит в вероятность через сигмоиду (так как учили BCE)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            
        all_probs.extend(probs)
        
    return all_probs

def main():
    # 1. Инициализация
    tokenizer, model, device = load_model(MODEL_PATH)
    
    # 2. Чтение данных
    print(f"Чтение файла {INPUT_FILE}...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except FileNotFoundError:
        print(f"Файл {INPUT_FILE} не найден. Проверь путь.")
        return

    if "text" not in df.columns:
        print("Ошибка: В CSV файле должна быть колонка 'text'.")
        return

    # Приводим к строкам (на случай ошибок в данных)
    texts = df["text"].astype(str).tolist()
    
    # 3. Запуск предсказания
    print(f"Обработка {len(texts)} строк...")
    probabilities = predict_batch(texts, tokenizer, model, device, BATCH_SIZE)
    
    # 4. Сохранение результатов
    df["score"] = probabilities
    
    # Можно сразу округлить, если нужна метка класса
    # df["label"] = (df["probability"] > 0.5).astype(int)
    
    print(f"Сохранение результатов в {OUTPUT_FILE}...")
    df[["id", "score"]].to_csv(OUTPUT_FILE, index=False)
    
    print("Готово! Пример первых строк:")
    print(df[["text", "score"]].head())

if __name__ == "__main__":
    main()