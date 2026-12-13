# Семантическое соответствие запроса и заголовка

Замороженный русскоязычный энкодер cointegrated/rubert-tiny2 кодирует два текста по отдельности. В LightGBM добавлена одна колонка — скалярное произведение нормированных CLS-векторов размерности 312. Существующие признаки совпадения слов, чисел и префиксов сохранены. Для отсутствующего текста возвращается NaN. Дообучение на поисковой разметке не проводилось.

Использована локальная копия весов с SHA-256 `26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894`. Для воспроизведения нужны config.json, tokenizer.json и model.safetensors этой модели. Источник модели — [cointegrated/rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2). Файл encoder.py реализует прямой проход трёх BERT-слоёв в PyTorch. Токенизация использует регистрозависимое разбиение слов и пунктуации и WordPiece из словаря модели. Ограничение длины — 30 токенов текста плюс CLS и SEP. Это собственная обработка текста; полное совпадение со всеми правилами Hugging Face для произвольного Unicode не проверялось.

Для обучения и NDCG используются полные активные выдачи. В тесте кодируются все кандидаты. Внутри дня каждый уникальный текст кодируется один раз. Сравнение по выдачам со слабым совпадением использует единое условие: даже лучший по покрытию кандидат содержит меньше половины уникальных токенов запроса.

Для вычисления из корня проекта после prepare.py:

```bash
python -m pip install torch==2.11.0 catboost==1.2.10
python -m experiments.semantic.experiment --data ./data --weights ./rubert-tiny2 --split train
python -m experiments.semantic.ensemble_eval
```

Отчёты находятся в reports/semantic.csv и reports/semantic_blend.csv. Каталог .cache/semantic предназначен для одной версии весов и одной схемы токенизации. Для другой версии использовать отдельный рабочий каталог.

Для формирования ответа с семантическим признаком:

```bash
python -m experiments.semantic.experiment --data ./data --weights ./rubert-tiny2 --split test
python -m experiments.semantic.final_lightgbm
python -m experiments.build_ensemble --data ./data --lightgbm semantic/lightgbm.csv --output semantic/answer
python -m ranking.verify --data ./data --submission semantic/answer/submission.csv --packed semantic/answer/ensemble-top10.txt
```
