# ЛР №4. Байесовская сеть — выявление сетевых вторжений

**Статус: PASS.** [Методичка](https://github.com/MikameO/mai-ml-labs-2026/blob/main/lab4/README.md) · [Ноутбук](lab4.ipynb) · [Данные](data/) · [Артефакты](artifacts/).

Датасет: [Cybersecurity Intrusion Detection Dataset (Kaggle)](https://www.kaggle.com/datasets/dnkumars/cybersecurity-intrusion-detection-dataset). Фактически 9537 строк / 11 столбцов, в модели 10 переменных включая цель (без session_id). Цель — `attack_detected`.

## Методика

- Экспертный DAG, сформированный по смыслу полей до анализа зависимостей.
- Stratified train/test 80/20 (7629/1908 наблюдений), seed 42. Дискретизация по квантилям train (3 интервала), без утечки.
- `MaximumLikelihoodEstimator` и `BayesianEstimator` (BDeu, ESS=10): 57 нулей в MLE-CPT, 0 в BDeu-CPT.
- Hill Climb + BIC с ограничением max_indegree=4 и лексикографическим разрешением равных score.
- Сравнение экспертного, автоматического и наивного байеса на одинаковом test, 3 запроса с частичным evidence.
- Анализ чувствительности к числу интервалов на внутренней validation, тест не участвует.

## Результат

| Модель | Balanced accuracy (↑) | Log-loss (↓) |
|---|---:|---:|
| Majority (train prior) | 0.5000 | 0.6875 |
| **Экспертная сеть BDeu** | **0.7347** | **0.4938** |
| Автоматическая сеть BDeu | 0.7608 | 0.4609 |
| Naive Bayes BDeu | 0.7560 | 0.4789 |

Порог: экспертная BA должна быть выше majority BA. Выполнено: 0.7347 > 0.5000, прирост 0.2347. Автоматическая структура показала лучший результат, однако это не доказательство корректности причинных связей.

![Экспертный DAG](artifacts/01_expert_dag.png)
![Автоматический DAG](artifacts/03_automatic_dag.png)

В графах совпало 1 направленное ребро, 3 развернулись, 6 остались только в экспертном и 2 появились только в автоматическом DAG. Например, автоматическая сеть обращает связь между IP репутацией и целевой переменной. Такой разворот может быть обусловлен эквивалентностью факторизаций или особенностями генерации данных.

[Метрики JSON](artifacts/metrics.json) · [Метрики моделей](artifacts/test_metrics.csv) · [Сравнение рёбер](artifacts/edge_comparison.csv) · [Три запроса](artifacts/probability_queries.csv).

## Запуск (из корня репозитория)

```powershell
python -m pip install -r lab4/requirements.txt
python scripts/run_notebooks.py lab4
python scripts/check_results.py lab4
```

Использован pgmpy 1.1.2; методические классы `MaximumLikelihoodEstimator`, `BayesianEstimator` и `HillClimbSearch` в этой версии пока доступны, но помечены deprecated. PyTorch для задачи не требуется. В ограниченной среде использован альтернативный `run_cells.py`, каждый notebook прогнан в отдельном свежем IPython-процессе.

Проверить самостоятельно: зарегистрирован ли датасет в таблице группы и нет ли другой работы с этим источником. Не утверждаем готовность модели к применению на реальном трафике.
