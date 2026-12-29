# Машинное обучение — лабораторные работы МАИ, 2026

Практический проект по классическому машинному обучению: от анализа данных до воспроизводимой оценки модели. Структура соответствует [заданиям курса](https://github.com/MikameO/mai-ml-labs-2026).

## Навигация

| Лабораторная | Задача | Материалы |
|---|---|---|
| 1 — Регрессия | Прогноз оценки качества вина | [Описание](lab1/README.md) · [Ноутбук](lab1/lab1.ipynb) · [Артефакты](lab1/artifacts/) |
| 2 — Классификация | Прогноз класса premium | [Описание](lab2/README.md) · [Ноутбук](lab2/lab2.ipynb) · [Артефакты](lab2/artifacts/) |
| 3 — Кластеризация | Сегментация клиентов | [Описание](lab3/README.md) · [Ноутбук](lab3/lab3.ipynb) · [Артефакты](lab3/artifacts/) |
| 4 — Байесовские сети | Выявление сетевых вторжений | [Описание](lab4/README.md) · [Ноутбук](lab4/lab4.ipynb) · [Артефакты](lab4/artifacts/) |

Все четыре лабораторные работы реализованы. Сохранены выводы ноутбуков, графики и фактические метрики. Все четыре порога приёмки пройдены.

## Результаты экспериментов

См. [RESULTS.md](RESULTS.md): зафиксированные метрики, модель, параметры, пороги и коммиты. В каждом каталоге `artifacts/` находятся CSV, JSON и графики с фактическими результатами.

## Как повторить

Проверенная версия Python: **3.12.16**. Из корня репозитория:

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyterlab
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Откройте нужный ноутбук `lab1/lab1.ipynb` … `lab4/lab4.ipynb`. В JupyterLab выберите Kernel → Restart Kernel and Run All Cells и сохраните ноутбук. Вычисление включает кросс-валидацию и подбор гиперпараметров; может занимать несколько минут.

Автоматизированная проверка стандартным Jupyter-ядром:

```bash
python scripts/run_notebooks.py lab1 lab2 lab3 lab4
python scripts/check_results.py
```

В ограниченной среде, где запуск ядра через локальные сокеты недоступен, есть альтернативный последовательный запуск в чистом IPython-процессе:

```bash
python scripts/run_cells.py lab1
python scripts/run_cells.py lab2
python scripts/run_cells.py lab3
python scripts/run_cells.py lab4
python scripts/check_results.py
```

Сохранённые в данном репозитории результаты получены вторым способом. Каждый ноутбук выполнен от первой до последней ячейки в отдельном свежем процессе; стандартный запуск ядра не удалось проверить из-за ограничений сокетов. Метрики и выходные файлы проверяются отдельно.

## Протокол экспериментов ЛР 1–2

- **Данные:** объединение красного и белого вина, признак `is_red`, удаление точных дубликатов до разбиения.
- **Разбиение:** 80/20, `random_state=42`; для классификации — стратификация по premium. Одинаковая процедура с исходными шаблонами курса, но разные split для ЛР 1 и 2.
- **Train:** EDA, кросс-валидация (5 фолдов), подбор гиперпараметров и порогов.
- **Test:** итоговая проверка заранее выбранной модели. Результаты test не используются для повторной настройки.
- **Дубликаты:** независимый диагностический эксперимент с новым разбиением сырых данных; результат не используется для лидерборда.
- **Важность признаков:** ассоциативная интерпретация, не доказательство причинно-следственной связи.
- **PR-AUC:** в ЛР 2 основной вариант — Average Precision (AP); трапецеидальная площадь также записана для сопоставимости.

Исходный архив UCI включён в [data/](data/README.md).

## Протокол экспериментов ЛР 3–4

- **ЛР 3:** [Wholesale customers](lab3/data/README.md); кластеризация по шести признакам, Channel только для внешней проверки ARI. K-means на исходной и логарифмированной шкалах после стандартизации, k=2…8, t-SNE для трех perplexity.
- **ЛР 4:** [Cybersecurity Intrusion Detection](lab4/data/README.md); экспертный DAG до корреляций, train/test 80/20 со стратификацией, границы дискретизации обучены на train. CPT с MLE/BDeu, автоматический DAG Hill Climb + BIC и наивный байес. Сравнение на отложенных данных.
- Проверка только новых работ: `python scripts/check_results.py lab3 lab4`.

Оригинальные архивы включены в проект; обычный запуск не требует сети. Версии основных библиотек зафиксированы в requirements.txt. 

## Структура репозитория

```text
.
├── README.md
├── RESULTS.md
├── requirements.txt
├── data/                 # Общий исходный архив Wine Quality + атрибуция
├── lab1/
│   ├── README.md
│   ├── lab1.ipynb
│   ├── requirements.txt
│   └── artifacts/        # Таблицы метрик, результаты CV, графики
├── lab2/
│   ├── README.md
│   ├── lab2.ipynb
│   ├── requirements.txt
│   └── artifacts/
├── lab3/
│   ├── README.md, lab3.ipynb, requirements.txt
│   ├── data/             # Wholesale customers
│   └── artifacts/
├── lab4/
│   ├── README.md, lab4.ipynb, requirements.txt
│   ├── data/             # Cybersecurity Intrusion Detection
│   └── artifacts/
└── scripts/              # Воспроизводимый запуск и проверка
```

## Публикация на GitHub

Архив содержит полноценную локальную папку `.git` с веткой `main`, отдельными коммитами четырёх работ и тегами прохождения порогов.

Создайте **пустой** репозиторий в своём аккаунте GitHub (без автоматически добавленного README), распакуйте архив и выполните из корня:

```bash
git status
git log --oneline --decorate
git remote add origin https://github.com/<account>/<repository>.git
git push -u origin main
git push origin --tags
```

Замените адрес на ссылку своего репозитория. Используйте обычную аутентификацию GitHub; не добавляйте пароли или токены в файлы проекта. Технический автор текущих коммитов — ML Labs; для последующих коммитов задайте своё настоящее имя и email в настройках Git. Репозиторий не опубликован автоматически.

## Источники

- [Репозиторий с условиями лабораторных](https://github.com/MikameO/mai-ml-labs-2026).
- Cortez et al. (2009), [Wine Quality](https://doi.org/10.24432/C56S3T), UCI, CC BY 4.0.
- Cardoso, M. (2013), [Wholesale customers](https://doi.org/10.24432/C5030X), UCI, CC BY 4.0.
- Samudrala, D. N. K., [Cybersecurity Intrusion Detection Dataset](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset), Kaggle, v2, MIT.
- Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*.

Проект предназначен для изучения методики. На защите важно уметь объяснить этапы подготовки данных, выбор модели, метрики, пороги и ограничения; сохранённые результаты не заменяют самостоятельную проверку и понимание.
