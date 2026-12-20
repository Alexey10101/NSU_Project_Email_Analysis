# DW-1 — второй этап обучения на RTX 3060

Веса и рабочие данные этапа находятся в Z:/DW1/stage2. Контрольные точки двух XLM-R сохранены отдельно от базового прогона.
Пороги ТЗ для письма — F1 и ROC-AUC не ниже 0,70, FPR не выше 0,20. Посимвольный F1 локализации — не ниже 0,60.
Кейс_1 оставлен для итоговой проверки базового цикла. Почтовые данные этапа ограничены размеченными наборами.

## Разбиения

В общем тесте PASTED 838 пар. Тест Multilingual содержит 15 пар. Для fusion зарезервированы 70 независимых групп, из них 12 для теста.
Вложения для fusion взяты из отдельного резерва Tiny-GenImage и добавлены части писем. Эта проверка имеет пилотный масштаб.

## Результаты

| Модель | Вариант | Датасет | Тест | F1 | ROC-AUC | FPR | Посимвольный F1 |
|---|---|---|---:|---:|---:|---:|---:|
| XLM-R classify | baseline native | LLMTrace Classification | 180 | 0.764 | 0.809 | 0.311 | — |
| XLM-R classify | baseline native | PASTED | 1676 | 0.552 | 0.693 | 0.236 | — |
| XLM-R classify | baseline native | Multilingual | 30 | 0.000 | 0.549 | 0.000 | — |
| XLM-R classify | stage2 native | LLMTrace Classification | 180 | 0.821 | 0.877 | 0.244 | — |
| XLM-R classify | stage2 validation_fpr10 | LLMTrace Classification | 180 | 0.816 | 0.877 | 0.178 | — |
| XLM-R classify | stage2 native | PASTED | 1676 | 0.786 | 0.862 | 0.202 | — |
| XLM-R classify | stage2 validation_fpr10 | PASTED | 1676 | 0.729 | 0.862 | 0.107 | — |
| XLM-R classify | stage2 native | Multilingual | 30 | 0.000 | 0.544 | 0.000 | — |
| XLM-R classify | stage2 validation_fpr10 | Multilingual | 30 | 0.000 | 0.544 | 0.000 | — |
| XLM-R spans | baseline native | LLMTrace Detection | 180 | 0.704 | 0.859 | 0.167 | 0.642 |
| XLM-R spans | baseline native | PASTED | 1676 | 0.476 | 0.773 | 0.080 | 0.362 |
| XLM-R spans | baseline native | Multilingual | 30 | 0.000 | 0.569 | 0.000 | 0.000 |
| XLM-R spans | stage2 native | LLMTrace Detection | 180 | 0.737 | 0.824 | 0.200 | 0.648 |
| XLM-R spans | stage2 native | PASTED | 1676 | 0.816 | 0.899 | 0.185 | 0.677 |
| XLM-R spans | stage2 native | Multilingual | 30 | 0.000 | 0.540 | 0.000 | 0.000 |
| XLM-R classify | llmtrace_calibration | LLMTrace Classification | 180 | 0.827 | 0.878 | 0.167 | — |
| XLM-R classify | llmtrace_calibration | PASTED | 1676 | 0.703 | 0.862 | 0.093 | — |
| XLM-R classify | llmtrace_calibration | Multilingual | 30 | 0.000 | 0.549 | 0.000 | — |
| XLM-R classify | pooled_calibration | LLMTrace Classification | 180 | 0.829 | 0.864 | 0.178 | — |
| XLM-R classify | pooled_calibration | PASTED | 1676 | 0.726 | 0.862 | 0.107 | — |
| XLM-R classify | pooled_calibration | Multilingual | 30 | 0.000 | 0.562 | 0.000 | — |
| catboost | baseline | PASTED | 1676 | 0.505 | 0.673 | 0.173 | — |
| text_style | baseline | PASTED | 1676 | 0.606 | 0.646 | 0.365 | — |
| paragraphs | baseline | PASTED | 1673 | 0.890 | 0.962 | 0.121 | 0.920 |
| catboost | stage2 | PASTED | 1676 | 0.535 | 0.659 | 0.212 | — |
| text_style | stage2 | PASTED | 1676 | 0.610 | 0.647 | 0.372 | — |
| paragraphs | stage2 | PASTED | 1673 | 0.834 | 0.921 | 0.117 | 0.858 |
| classic | same test split | Tiny-GenImage | 116 | 0.547 | 0.622 | 0.190 | — |
| resnet18 | same test split | Tiny-GenImage | 116 | 0.712 | 0.837 | 0.155 | — |
| characters | stage2 | Multilingual | 30 | 0.300 | 0.542 | 0.133 | — |
| HTML | baseline | historical_test | 21 | 0.000 | 0.551 | 0.000 | — |
| HTML | baseline | pasted_rendered_test | 200 | 0.000 | 0.490 | 0.000 | — |
| HTML | historical | historical_test | 21 | 0.000 | 0.551 | 0.000 | — |
| HTML | historical | pasted_rendered_test | 200 | 0.000 | 0.480 | 0.000 | — |
| HTML | mixed | historical_test | 21 | 0.435 | 0.510 | 0.286 | — |
| HTML | mixed | pasted_rendered_test | 200 | 0.392 | 0.602 | 0.150 | — |
| FastDetector | FastDetector | all | 369 | 0.368 | 0.545 | 0.249 | — |
| FastDetector | FastDetector | PASTED | 320 | 0.379 | 0.553 | 0.256 | — |
| FastDetector | FastDetector | Multilingual | 28 | 0.222 | 0.505 | 0.143 | — |
| FastDetector | FastDetector | HTML_AI/data_v2 | 21 | 0.364 | 0.490 | 0.286 | — |
| CatBoost | without_fast | all | 369 | 0.484 | 0.601 | 0.210 | — |
| CatBoost | without_fast | PASTED | 320 | 0.511 | 0.610 | 0.219 | — |
| CatBoost | without_fast | Multilingual | 28 | 0.300 | 0.531 | 0.214 | — |
| CatBoost | without_fast | HTML_AI/data_v2 | 21 | 0.000 | 0.505 | 0.000 | — |
| CatBoost | with_fast | all | 369 | 0.439 | 0.593 | 0.238 | — |
| CatBoost | with_fast | PASTED | 320 | 0.455 | 0.604 | 0.231 | — |
| CatBoost | with_fast | Multilingual | 28 | 0.400 | 0.487 | 0.429 | — |
| CatBoost | with_fast | HTML_AI/data_v2 | 21 | 0.000 | 0.526 | 0.000 | — |
| Fusion | all_blocks | fusion / all | 52 | 0.387 | 0.730 | 0.042 | — |
| Fusion | without_catboost | fusion / all | 52 | 0.364 | 0.740 | 0.125 | — |
| Fusion | without_html | fusion / all | 52 | 0.457 | 0.717 | 0.125 | — |
| Fusion | without_fast | fusion / all | 52 | 0.412 | 0.746 | 0.125 | — |
| Fusion | without_multilingual | fusion / all | 52 | 0.323 | 0.761 | 0.083 | — |
| Fusion | without_spans | fusion / all | 52 | 0.408 | 0.697 | 0.083 | — |
| Fusion | without_image | fusion / all | 52 | 0.408 | 0.762 | 0.083 | — |
| Fusion | without_image_net | fusion / all | 52 | 0.143 | 0.634 | 0.083 | — |
| Fusion | legacy | fusion / all | 52 | 0.500 | 0.504 | 0.500 | — |

В metrics.csv сохранены все срезы и матрицы ошибок. Дополнительный порог XLM-R получен только на валидации.
Для HTML отдельно показана проверка исторических EML и тест текстовых пар PASTED с искусственной HTML-вёрсткой.
Дополнительные языковые срезы и пороги сохранены в xlmr_language_calibration.json, сравнение групп HTML-признаков — в html_feature_ablation.json.
Прежний классификатор текстовых признаков не сохранял список обучающих групп. Сравнение этого варианта помечено ограничением в JSON.
