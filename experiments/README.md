# История экспериментов

Для повторения финального решения достаточно [make_e12.py](../make_e12.py). Здесь собраны исследовательские скрипты и исходные отчёты. Команды запускаются из корня проекта после [установки зависимостей](../README.md#запуск). Сохранённые метрики находятся в `experiments/reports/`. Новые запуски пишут в `reports/`, `.cache/` и `candidates/`.

| Серия | Что проверяли | Результат |
|---|---|---|
| E0–E5 | История запроса, BM25, число деревьев, усреднение по seed | [Локальные метрики](reports/improve_causal.csv) и [исходный критерий](experiment-improve.md). Первый отбор сохранил E0. Позже E5 улучшила результат на Stepik. |
| E6–E7 | BM25 в CatBoost с историей запроса и без неё | [E6](reports/e6_comparison.csv) и [E7](reports/e7_comparison.csv) уступили E5 на дне 4. |
| E8–E12 | Статистики показов, история по тексту, линейная модель, ранкеры и смеси | [Отбор](reports/series_selection.json) прошли E8_all и E12. Победила E12. [Методика](E8-E12.md) и [интервалы](reports/experiments.csv). |
| E13–E14 | Поправка к pctr и сравнение с похожими объявлениями | [Обе модели](reports/e13_e14.csv) уступили E12 на CV. [Методика](E13-E14.md). |

Отдельная проверка [ruBERT](semantic/README.md) описана в [протоколе](experiment-embeddings.md). В финальное решение энкодер не входит.

## Воспроизведение

Для сравнения E0–E5 и расчёта BM25 выполните

```bash
python -m ranking.prepare --data ./data
python -m experiments.improve --data ./data
```

Исходные скрипты формирования отдельных ответов доступны как модули `experiments.make_e5_submission`, `experiments.make_e6_submission` и `experiments.make_e7_submission`. Список параметров выводит флаг `--help`.

Для повторения отбора E8–E12 в чистой копии проекта выполните

```bash
python -m experiments.run_experiments --data ./data
```

Для независимого запуска E13 и E14 в другой чистой копии выполните

```bash
python -m experiments.make_e13_e14 --data ./data --prepare
python -m experiments.audit_e13_e14
```

В сохранённом [отчёте проверки](reports/series_audit.json) поле `file` содержит имя на момент обучения. Принятый файл перенесён в [submission.txt](../submission.txt) без изменения содержимого.
