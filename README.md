# Ранжирование объявлений в поиске Avito (Learning to Rank)

Решение задачи ранжирования объявлений в поисковой выдаче Avito по метрике **NDCG@10** (линейное усиление `0/1/3`, разрешение ничьих по лексикографическому `item_id`, усреднение по выдачам с `target > 0`).

## Результаты

| Модель | Holdout (день 4) | LODO CV (5 дней) | Stepik NDCG@10 |
|---|---|---|---|
| Случайный порядок (`score = 0`) | 0.17777 | 0.17615 ± 0.00131 | — |
| Бейзлайн по `pctr` (`sub01_pctr.txt`) | 0.26356 | 0.27471 ± 0.00981 | **0.26170417** |
| **LightGBM LambdaRank, 115 признаков (`sub02_lgbm_v1_clean.txt`)** | **0.30339** | **0.30868 ± 0.00441** | **0.30086942** |

Финальное решение: 5-fold Leave-One-Day-Out ансамбль LightGBM (`objective="lambdarank"`, `label_gain=[0, 1, 3]`, z-score нормировка скоров внутри каждой выдачи) на 4 модульных блоках признаков (внутривыдачные нормировки `pctr`/цены/возраста, история пользователя, лексическая релевантность с лемматизацией `pymorphy3` + BM25 + символьные n-граммы TF-IDF + совпадение чисел/латиницы, частотные признаки без таргета).

---

## Структура репозитория

```text
├── notebooks/
│   └── 01_eda.ipynb          # Разведочный анализ данных (EDA)
├── src/
│   ├── config.py             # Пути к данным, признакам и сабмитам
│   ├── prepare_data.py       # Конвертация CSV -> компактный Parquet + справочники
│   ├── metrics.py            # Векторизованная метрика NDCG@10 (Polars)
│   ├── validation.py         # Holdout (день 4), 5-fold LODO, фильтрация позитивных выдач
│   ├── features.py           # Генерация 4 блоков признаков в data/features/
│   ├── train_lgbm.py         # Обучение 5-fold LODO LightGBM, SHAP, генерация сабмита
│   └── submission.py         # Проверки скоров, сборка CSV и упаковка через pack_submission.py
├── pyproject.toml            # Зависимости проекта (Python 3.13, uv)
└── uv.lock
```

---

## Требования и установка

- **Python 3.13**
- Менеджер зависимостей **[uv](https://docs.astral.sh/uv/)**
- **Для macOS:** библиотека OpenMP для LightGBM:
  ```bash
  brew install libomp
  ```

Установка зависимостей проекта:

```bash
uv sync
```

---

## Подготовка исходных данных

Данные не хранятся в репозитории. Перед запуском поместите файлы задания в папку `assignments_files/` в корне проекта:

```text
assignments_files/
├── train.csv.gz
├── test.csv.gz
├── sample_submission.csv
└── pack_submission.py
```

---

## Инструкция по запуску (полное воспроизведение)

Все команды выполняются из корня репозитория.

### 1. Подготовка компактных Parquet-файлов и справочников
Переводит `train.csv.gz` и `test.csv.gz` в компактные типы, выносит уникальные тексты (`query`, `title`) и маппинги ID в отдельные справочники и сортирует строки по `(search_id_code, item_id_code)`:

```bash
mkdir -p data
uv run python -m src.prepare_data
```

*Результат:* `data/train.parquet`, `data/test.parquet`, `data/item_id_map.parquet`, `data/search_id_map.parquet`, `data/queries.parquet`, `data/titles.parquet`.

### 2. Генерация признаков
Считает 4 блока признаков (`b1_context`, `b2_history`, `b3_text`, `b4_freq`) для `train` и `test` с автоматическими проверками целостности:

```bash
uv run python -m src.features
```

*Результат:* 8 parquet-файлов в `data/features/`.

### 3. Обучение модели и сборка финального сабмита
Обучает 5-fold LODO LightGBM LambdaRank на 115 чистых признаках, выводит локальные метрики NDCG@10, важности признаков (gain и TreeSHAP), сохраняет OOF/test-прогнозы в `data/oof/` и упаковывает готовый сабмит в `submissions/`:

```bash
uv run python -m src.train_lgbm
```

*Результат:*
- CSV с прогнозами: `submissions/sub02_lgbm_v1_clean.csv`
- Упакованный файл для сдачи в Stepik: `submissions/sub02_lgbm_v1_clean.txt`

> **Примечание:** `pack_submission.py` не перезаписывает существующий выходной `.txt`-файл. При повторном запуске удалите старый `submissions/sub02_lgbm_v1_clean.txt` или измените параметр `submission_name` в `src/train_lgbm.py`.

---

## Дополнительно

- **Самопроверка валидации и бейзлайнов:**
  ```bash
  uv run python -m src.validation
  ```
- **Сборка калибровочного сабмита по `pctr` (`submissions/sub01_pctr.txt`):**
  ```bash
  uv run python -m src.submission
  ```
- **Ноутбук с EDA:**
  ```bash
  uv run jupyter notebook notebooks/01_eda.ipynb
  ```
