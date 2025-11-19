# CodeDiffusionLM

CodeDiffusionLM — учебный проект по обучению и инференсу компактной диффузионной модели для автодополнения кода локально. Мы исследуем, как адаптировать современные подходы к генерации кода для запуска на потребительской GPU и предоставления API для IDE и внутренних сервисов.

## Стек и инструменты

- Python 3.11+
- PyTorch + Transformers для обучения и инференса
- Diffusion-based архитектуры для генерации кода
- Ruff для статического анализа и форматирования кода
- Pre-commit для автоматизации проверок

## Структура репозитория

- `docs/` — документация проекта, включая ML System Design Document
- `src/` — прототипы тренировки и локального API (будет заполнено в следующих итерациях)
- `tests/` — тесты (будут добавлены по мере разработки)

## Быстрый старт

1. Установите зависимости для pre-commit:

   ```bash
   pip install --upgrade pip
   pip install pre-commit
   ```

2. Установите git-хуки:

   ```bash
   pre-commit install
   ```

3. Запустите проверки вручную (опционально):

   ```bash
   pre-commit run --all-files
   ```

## Полезные ссылки

- [Ruff](https://docs.astral.sh/ruff/)
- [Pre-commit](https://pre-commit.com/)
- [ML System Design Doc Template](https://github.com/IrinaGoloshchapova/ml_system_design_doc_ru/blob/main/ML_System_Design_Doc_Template.md)
