# CodeDiffusionLM

Компактная диффузионная модель для автодополнения Python кода с локальным развертыванием.

## 📋 Описание проекта

CodeDiffusionLM - это ML-система для генерации Python кода, основанная на диффузионных моделях. Проект предназначен для локального развертывания на потребительской GPU (NVIDIA RTX 4090) с минимальной задержкой и без отправки данных в облако.

**Ключевые особенности:**
- 🚀 Компактная архитектура (~100-250M параметров)
- 🔒 Полностью локальное развертывание (приватность данных)
- ⚡ задержка < 500ms на запрос
- 🎯 Обучение на Python коде (CodeParrot dataset)
- 🛠️ REST API для интеграции с IDE

## 🗂️ Структура проекта

```
codeDiffusionLM/
├── data/                           # Данные
│   ├── raw/                        # Сырые данные
│   ├── processed/                  # Обработанные данные
│   └── cache/                      # Кеш HuggingFace datasets
├── docs/                           # Документация
│   └── ml_system_design_doc.md    # ML System Design Document
├── notebooks/                      # Jupyter notebooks
│   └── eda_codeparrot.ipynb       # EDA анализ датасета
├── src/                            # Исходный код
│   ├── data_loader.py             # Загрузка и подготовка данных
│   ├── model.py                   # Архитектура модели (TODO)
│   ├── train.py                   # Обучение модели (TODO)
│   ├── inference.py               # Inference (TODO)
│   └── api_server.py              # API сервер (TODO)
├── pyproject.toml                 # Зависимости проекта
└── README.md                      # Этот файл
```

## 🔧 Установка

### Требования

- Python 3.10+
- NVIDIA GPU с CUDA (рекомендуется RTX 4090 с 24 GB VRAM)
- 64 GB RAM
- ~50 GB свободного места на диске

### Установка зависимостей

```bash
git clone https://github.com/your-username/codeDiffusionLM.git
cd codeDiffusionLM

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

### Создание requirements.txt

```bash
cat > requirements.txt << EOF
# Core ML libraries
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0
diffusers>=0.18.0

# Data processing
pandas>=2.0.0
numpy>=1.24.0
tqdm>=4.65.0

# Visualization
matplotlib>=3.7.0
seaborn>=0.12.0
jupyterlab>=4.0.0

# API
fastapi>=0.100.0
uvicorn>=0.22.0
pydantic>=2.0.0

# Monitoring
wandb>=0.15.0
tensorboard>=2.13.0

# Development
pytest>=7.3.0
black>=23.3.0
ruff>=0.0.270
mypy>=1.3.0
EOF
```

## 📊 EDA и подготовка данных


**Результаты EDA:**
- Train датасет: ~5.1M Python файлов
- Validation датасет: 61,373 файлов (отдельный датасет)
- Средний размер файла: ~3.5 KB
- Средняя доля алфавитных символов: 0.59
- После фильтрации ожидается: ~3-4M train + ~50-55K validation
- Выявлены проблемы: 
  - Дубликаты, выбросы по размеру, файлы с низким качеством
  - Чрезмерные комментарии (лицензии, мультиязычность)
  - Плохой код (legacy, anti-patterns, Python 2)

### 2. Загрузка и подготовка данных

```bash
# Загрузка и обработка датасета (для теста - 10K примеров)
python src/data_loader.py
```

**Процесс обработки:**
1. Загрузка train из HuggingFace (`codeparrot/codeparrot-clean-train`)
2. Загрузка validation из HuggingFace (`codeparrot/codeparrot-clean-valid`)
3. Фильтрация по качеству (для обоих датасетов):
   - Размер файла: 500 ≤ size ≤ 100,000 байт
   - Качество кода: alpha_frac ≥ 0.4
   - Ограничение популярности: copies ≤ 5
   - Исключение автогенерированного кода
4. Токенизация с Qwen3-0.6B tokenizer (параметры длины TBD)
5. Финальное тестирование: HumanEval, HumanEval-Infilling, MBPP

**Важно:** Датасеты CodeParrot уже очищены от дубликатов командой HuggingFace, поэтому дополнительная дедупликация не требуется. Поле `copies` используется только для фильтрации чрезмерно популярных паттернов.

**Результат:** 
- Train: ~3-4M примеров (100% train данных)
- Validation: ~50-55K примеров (из отдельного датасета)
- Test: Используются бенчмарки (HumanEval, HumanEval-Infilling, MBPP)
- Сохранено в `data/processed/codeparrot_tokenized/`

## 🧠 Обучение модели

### Baseline модель: Qwen3 100M

Доступен скрипт обучения с YAML-конфигами: `python src/train.py --config <config>`.

- **LLaMA (pretrained):**
  ```bash
  python src/train.py --config configs/train_llama_1b.yaml
  ```
  Использует готовые веса, выбор размера и модели задаётся полями `model.family=llama`, `model.pretrained`, `model.size`.

- **LLaDA (from scratch, LLaMA-style):**
  ```bash
  python src/train.py --config configs/train_llada_tiny.yaml
  ```
  Использует локальную реализацию из `src/llada/` с пресетами (`tiny/small/medium`) или кастомными параметрами через поля `model.hidden_size`, `model.num_hidden_layers` и т.д.

- **Серийный запуск LLaDA по размерам (tiny/small/medium):**
  ```bash
  bash scripts/train_llada_sizes.sh configs/train_llada_tiny.yaml tiny small medium
  ```
  Bash-скрипт генерирует конфиги под каждый размер и последовательно вызывает `src/train.py`. Если не указать размеры, по умолчанию запустит `tiny small medium`.

### Оценки моделей через LLM-as-judge
Пример агрегированных результатов LLM-as-judge (Qwen3-8B-Instruct) на 50 запросах:
- Диффузия выигрывает: ~5%
- Ничья: ~20%
- Диффузия проигрывает: ~75%

Основные секции конфига:
- `experiment`: имя прогона, путь сохранения, seed.
- `model`: выбор семейства (`llama` или `llada`), размер/пресет, путь к токенизатору и dtype.
- `data`: путь к токенизированному датасету (`load_from_disk`) или авто-подготовка из CodeParrot, `max_length`, `num_proc`.
- `training`: батч/градиентные шаги, lr/weight_decay, fp16/bf16, чекпоинты/логирование.
- `lora`: включить/отключить LoRA, задать r/alpha/dropout и целевые модули.


----
# В будущем

## 🚀 Inference и API

### Локальный inference

```bash
# TODO: Будет добавлено
python src/inference.py \
  --model checkpoints/diffusion_v1.pt \
  --context "def fibonacci(n: int):\n    " \
  --max_tokens 128
```

### Запуск API сервера

```bash
# TODO: Будет добавлено
python src/api_server.py --host 0.0.0.0 --port 8000
```

**API Endpoints:**
- `POST /completion` - генерация кода
- `GET /health` - проверка доступности
- `GET /metrics` - Prometheus метрики

**Пример запроса:**
```bash
curl -X POST http://localhost:8000/completion \
  -H "Content-Type: application/json" \
  -d '{
    "context": "def calculate_sum(a: int, b: int):\n    ",
    "max_tokens": 64,
    "temperature": 0.8
  }'
```
----

## 📈 Метрики и мониторинг

**Основные метрики:**
- **Pass@k:** Процент корректных генераций (k=1,10,100)
- **CodeBLEU:** N-gram + AST similarity
- **Compilation Rate:** Процент синтаксически корректного кода
- **Latency:** Время генерации (p50, p95, p99)
- **LLM-as-judge:** оценка большой моделью

**Мониторинг:**
- TensorBoard для визуализации обучения

## 📖 Документация

Подробная документация доступна в:
- [ML System Design Document](docs/ml_system_design_doc.md) - полное описание системы
- [EDA Notebook](notebooks/eda_codeparrot.ipynb) - анализ данных
- [API Documentation](docs/api.md) - описание API (TODO)

## 🗺️ Дорожная карта

- [x] **Этап 1:** Подготовка данных (2 недели)
  - [x] EDA анализ датасета CodeParrot
  - [x] Скрипт загрузки и обработки данных
  - [x] Документация процесса подготовки данных
- [ ] **Этап 2:** Обучение baseline модели (3 недели)
  - [ ] train qwen3 на CodeParrot
  - [ ] Evaluation на HumanEval
  - [ ] Обучение диффузионной модели
- [ ] **Этап 3:** Оптимизация inference (1 неделя)
  - [ ] Quantization (FP16/INT8)
  - [ ] DDIM sampling для ускорения
  - [ ] Benchmarking латентности
- [ ] **Этап 4:** Разработка API (2 недели)
  - [ ] FastAPI сервер
  - [ ] Batch inference
  - [ ] Документация API
- [ ] **Этап 5:** Мониторинг и тестирование (1 неделя)
  - [ ] Prometheus + Grafana
  - [ ] Integration tests
  - [ ] User feedback loop


## 📄 Лицензия

Датасет CodeParrot содержит код с различными open-source лицензиями (MIT, Apache 2.0, BSD, GPL). 
При использовании модели необходимо учитывать условия соответствующих лицензий.

## 📬 Контакт

- Email: **nikitinm117@gmail.com**



**Текущая версия:** 0.0.1 (Data Preparation Phase)
