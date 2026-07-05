import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sentence_transformers import SentenceTransformer, util
from sklearn.manifold import TSNE

plt.rcParams["figure.figsize"] = (10, 6)

# Загружаем данные

with open("code_corpus.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

with open("eval_questions.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

# Берем только первые 15 вопросов согласно заданию
questions = questions[:15]

print(f"Функций: {len(corpus)}")
print(f"Запросов: {len(questions)}")

# Создаем DataFrame

df = pd.DataFrame(corpus)

print(df.head())

print("\nКатегории:\n")
print(df["category"].value_counts())

print("\nЯзыки:\n")
print(df["language"].value_counts())

# График

df["category"].value_counts().plot(kind="bar")

plt.title("Количество функций по категориям")
plt.xlabel("Категория")
plt.ylabel("Количество")

plt.tight_layout()
plt.show()

# Подготавливаем текст для моделей

docs = []

for item in corpus:

    text = (
        f"{item['function_name']}\n"
        f"{item['description']}"
    )

    docs.append(text)

print("\nПример документа:\n")
print(docs[0])

# Модели

models = {
    "MiniLM": "paraphrase-multilingual-MiniLM-L12-v2",
    "MPNet": "paraphrase-multilingual-mpnet-base-v2",
    "LaBSE": "sentence-transformers/LaBSE"
}

# Поиск похожих функций

def search(query, model, embeddings, top_k=3):

    query_embedding = model.encode(
        query,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        query_embedding,
        embeddings
    )[0]

    best = np.argsort(
        scores.cpu().numpy()
    )[::-1][:top_k]

    result = []

    for idx in best:

        result.append({

            "id": corpus[idx]["id"],

            "function_name": corpus[idx]["function_name"],

            "score": float(scores[idx]),

            "index": idx

        })

    return result


# Precision@3

def precision_at_3(model, embeddings):

    correct = 0

    for q in questions:

        found = search(

            q["query"],

            model,

            embeddings,

            top_k=3

        )

        predicted = []

        for item in found:
            predicted.append(item["id"])

        if q["correct_chunk_id"] in predicted:
            correct += 1

    return correct / len(questions)


print("\nПервый запрос:\n")
print(questions[0]["query"])

print("\nПравильный ответ:\n")
print(questions[0]["correct_chunk_id"])

results = []

loaded_models = {}

all_embeddings = {}

# Загружаем модели и создаем эмбеддинги

for model_name, model_path in models.items():

    print(f"\nЗагрузка модели: {model_name}")

    model = SentenceTransformer(model_path)

    loaded_models[model_name] = model

    embeddings = model.encode(
        docs,
        convert_to_tensor=True,
        show_progress_bar=True
    )

    all_embeddings[model_name] = embeddings

    score = precision_at_3(model, embeddings)

    results.append({
        "Модель": model_name,
        "Precision@3": round(score, 3)
    })

    print(f"Precision@3 = {score:.3f}")

# Таблица результатов

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Precision@3",
    ascending=False
)

print("\nРезультаты:\n")
print(results_df)

# График сравнения

plt.figure(figsize=(8, 5))

plt.bar(
    results_df["Модель"],
    results_df["Precision@3"]
)

plt.ylim(0, 1)

plt.title("Сравнение моделей")
plt.ylabel("Precision@3")

for i, value in enumerate(results_df["Precision@3"]):
    plt.text(
        i,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.show()

# Выбираем лучшую модель

best_model_name = results_df.iloc[0]["Модель"]

best_model = loaded_models[best_model_name]

best_embeddings = all_embeddings[best_model_name]

print(f"\nЛучшая модель: {best_model_name}")

# Проверим поиск на первом запросе

query = questions[0]["query"]

print("\nПример запроса:")
print(query)

found = search(
    query,
    best_model,
    best_embeddings,
    top_k=3
)

print("\nTop-3 результата:\n")

for i, item in enumerate(found, start=1):

    print(f"{i}. {item['function_name']}")
    print(f"   similarity = {item['score']:.3f}")

    print(f"   id = {item['id']}")

    print()

# Несколько случайных запросов

print("=" * 60)
print("Проверка поиска")
print("=" * 60)

for q in questions[:5]:

    print("\nЗапрос:")

    print(q["query"])

    answer = search(
        q["query"],
        best_model,
        best_embeddings,
        top_k=1
    )

    print("Найдено:")

    print(answer[0]["function_name"])

    print("-" * 40)

# Визуализация эмбеддингов

labels = df["category"]

unique_labels = labels.unique()

label_to_num = {}

for i, label in enumerate(unique_labels):
    label_to_num[label] = i

colors = labels.map(label_to_num)

tsne = TSNE(
    n_components=2,
    random_state=42,
    perplexity=15
)

points = tsne.fit_transform(best_embeddings.cpu().numpy())

plt.figure(figsize=(10, 8))

plt.scatter(
    points[:, 0],
    points[:, 1],
    c=colors,
    cmap="tab10",
    s=50
)

plt.title(f"t-SNE ({best_model_name})")
plt.xlabel("X")
plt.ylabel("Y")

plt.show()


# Анализ ошибок

errors = []

for q in questions:

    answer = search(
        q["query"],
        best_model,
        best_embeddings,
        top_k=3
    )

    ids = []

    for item in answer:
        ids.append(item["id"])

    if q["correct_chunk_id"] not in ids:

        errors.append({
            "query": q["query"],
            "expected": q["correct_chunk_id"],
            "found": ids
        })

print(f"\nКоличество ошибок: {len(errors)}")

if len(errors) > 0:

    print("\nНесколько примеров:\n")

    for error in errors[:5]:

        print("-" * 60)

        print("Запрос:")
        print(error["query"])

        print()

        print("Ожидалось:")
        print(error["expected"])

        print()

        print("Получено:")
        print(error["found"])

        print()


# Проверка нескольких своих запросов

my_queries = [

    "Как проверить JWT токен?",

    "Удалить пользователя",

    "Получить HTTP запрос",

    "Проверить пароль",

    "Отправить email",

    "Создать JWT",

    "Валидация email",

    "Преобразовать JSON"

]

print("=" * 60)
print("Проверка собственных запросов")
print("=" * 60)

for query in my_queries:

    result = search(
        query,
        best_model,
        best_embeddings,
        top_k=1
    )

    print(f"\nЗапрос: {query}")

    print(f"Функция: {result[0]['function_name']}")

    print(f"Similarity: {result[0]['score']:.3f}")


# Сравнение русского и английского

tests = [

    ("Как проверить JWT токен?", "How to verify JWT token?"),

    ("Удалить пользователя", "Delete user"),

    ("Создать пароль", "Generate password"),

    ("Отправить email", "Send email")

]

print("\n" + "=" * 60)
print("Русские и английские запросы")
print("=" * 60)

for ru, en in tests:

    ru_result = search(
        ru,
        best_model,
        best_embeddings,
        top_k=1
    )

    en_result = search(
        en,
        best_model,
        best_embeddings,
        top_k=1
    )

    print(f"\nRU: {ru}")
    print(f"→ {ru_result[0]['function_name']}")

    print(f"EN: {en}")
    print(f"→ {en_result[0]['function_name']}")


# Итоговая таблица

results_df = results_df.reset_index(drop=True)

print("\nИтоговая таблица:\n")

print(results_df)


# Небольшой вывод

print("\n" + "=" * 60)
print("Вывод")
print("=" * 60)

print(f"""
Было протестировано {len(models)} модели.

Лучший результат показала модель {best_model_name}.

Для оценки использовалась метрика Precision@3.

Также была построена t-SNE визуализация,
проведен анализ ошибок и протестирован поиск
по собственным запросам на русском и английском языках.
""")