# -*- coding: windows-1251 -*-
import pandas as pd
import json
import os
import sys
import io
import requests
import re


API_KEY = "API_KEY"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "meta-llama/llama-3.2-3b-instruct"

CSV_PATH = "healthcare_disease_prediction_dataset.csv"
LIMIT = 20


def clean_and_parse_json(raw_text):
    
    if "```json" in raw_text:
        raw_text = raw_text.split("```json")[1].split("```")[0]
    elif "```" in raw_text:
        raw_text = raw_text.split("```")[1].split("```")[0]
    
    
    raw_text = raw_text.strip()
    
    
    match = re.search(r'\{.*\}', raw_text, re.DOTALL)
    if match:
        raw_text = match.group(0)
    
    
    raw_text = re.sub(r',\s*}', '}', raw_text)
    raw_text = re.sub(r',\s*\]', ']', raw_text)
    
    return json.loads(raw_text)


sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

print(f"Текущая папка: {os.getcwd()}")
print(f"Ищу файл: {CSV_PATH}")

if not os.path.exists(CSV_PATH):
    print(f"\n Ошибка: файл не найден!")
    sys.exit(1)

print(" Файл найден!")

df = pd.read_csv(CSV_PATH, encoding='utf-8')
print(f"Загружено {len(df)} строк. Берём первые {LIMIT} для теста.")

sample = df.head(LIMIT)

results = []

for idx, row in sample.iterrows():
    age = row['Age']
    gender = row['Gender']
    bp = row['Blood Pressure']
    cholesterol = row['Cholesterol']
    glucose = row['Glucose']
    smoking = row['Smoking']
    alcohol = row['Alcohol Consumption']
    exercise = row['Exercise']
    bmi = row['BMI']
    family_history = row['Family History']
    
    print(f"\nОбработка пациента {idx+1}: возраст {age}, {gender}")
    
    # Упрощённый промпт — меньше шансов на ошибку
    prompt = f"""
Ты — медицинский аналитик. Оцени риск болезни сердца у пациента по шкале high/medium/low.

Данные:
Возраст: {age}
Пол: {gender}
Давление: {bp}
Холестерин: {cholesterol}
Глюкоза: {glucose}
Курит: {smoking}
Алкоголь: {alcohol}
Спорт: {exercise}
ИМТ: {bmi}
Семейная история: {family_history}

Верни ТОЛЬКО JSON. Используй простые кавычки внутри текста, убери лишние запятые.
Формат:
{{"patient_id": {idx+1}, "age": {age}, "heart_disease_risk": "high", "confidence": 0.8, "key_factors": ["фактор1", "фактор2"], "recommendation": "текст"}}
"""
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Medical Analysis Script"
    }
    
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1  # снизил температуру для более стабильного ответа
    }
    
    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        
        if response.status_code != 200:
            print(f"   Ошибка API: {response.status_code}")
            results.append({"patient_id": idx+1, "error": f"HTTP {response.status_code}", "heart_disease_risk": "error"})
            continue
        
        data = response.json()
        answer = data['choices'][0]['message']['content']
        
        print(f"  Ответ модели: {answer[:150]}...")
        

        parsed = clean_and_parse_json(answer)
        
        
        if 'heart_disease_risk' not in parsed:
            parsed['heart_disease_risk'] = "unknown"
        if 'confidence' not in parsed:
            parsed['confidence'] = 0.5
        if 'key_factors' not in parsed:
            parsed['key_factors'] = []
        if 'recommendation' not in parsed:
            parsed['recommendation'] = "Нет рекомендации"
        
        results.append(parsed)
        print(f"   Риск: {parsed['heart_disease_risk']}, уверенность: {parsed['confidence']}")
        
    except json.JSONDecodeError as e:
        print(f"   Ошибка парсинга JSON: {e}")
        print(f"     Сырой ответ: {answer[:200]}...")
        results.append({
            "patient_id": idx+1,
            "error": "JSON parsing error",
            "raw_response": answer[:300],
            "heart_disease_risk": "error"
        })
    except Exception as e:
        print(f"   Ошибка: {e}")
        results.append({"patient_id": idx+1, "error": str(e), "heart_disease_risk": "error"})


output_file = "data.json"
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n\n Готово! Обработано {len(results)} пациентов.")
print(f" Результат сохранён в {output_file}")

