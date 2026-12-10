# Обучение HTML-модели и CatBoost

Для работы нужен обычный CPython 3.11 или новее. В текущем проекте основное `.venv` переведено на CPython 3.12: MinGW-окружение не подходило для готового пакета CatBoost.

Команды ниже запускаются из корня проекта. В PowerShell используй `& .\.venv\Scripts\python.exe` вместо `python`, если окружение не активировано.

```text
python -m pip install --upgrade "pip>=25.1"
python -m pip install -e ".[training]"
```

Файлы разложены так:

- `build_table.py` собирает признаки и проверяет разбиения.
- `train_boosting.py` обучает CatBoost и калибрует оценку на validation.
- `data` содержит CSV с признаками и JSON с описанием таблицы.
- `reports` содержит метрики, порог и важность признаков.
- `logs/catboost` содержит журналы текущего обучения.
- `logs/legacy_catboost` содержит старые журналы, сохранённые для истории.
- обученные модели, их описание и калибровки находятся в `models` в корне проекта.

## HTML-модель

SpamAssassin содержит реальные HTML-письма, но не содержит парных ИИ-версий. Метки spam/ham не используются как метки ИИ. PASTED подходит для текста, но не для обучения HTML-классификатора.

Сначала запусти свою локальную LLM с OpenAI-совместимым API. Затем создай пары:

```text
python scripts/build_html_dataset.py --base-url http://127.0.0.1:1234/v1 --model ИМЯ_МОДЕЛИ --limit 120
python analysis/html_analyze.py --train --dataset datasets/HTML_AI/data_v2
```

Для локальных весов transformers можно обойтись без отдельного API-сервера. После загрузки Qwen в стандартный кэш:

```text
python scripts/build_html_dataset.py --local-model Qwen/Qwen2.5-0.5B-Instruct --ham-only --limit 180 --variants 2 --output datasets/HTML_AI/data_v2
```

Локальная пилотная выборка `datasets/HTML_AI/data_v2` содержит 67 исходных групп и 199 EML (67 оригиналов и 132 правки). Старый набор `data` оставлен отдельно. Модель на новой выборке пока не обучалась.

При частичной правке сохраняется исходная разметка вокруг выбранного фрагмента и альтернативный plain-text. Полностью синхронизировать его с новым HTML без дополнительных искусственных правок пока нельзя. HTML-пары отличаются от текстовых пар, поэтому используются для HTML и общего индекса.

Если в локальном API доступна ровно одна модель, `--model` можно не указывать. Ключ при необходимости читается из переменной окружения `LOCAL_LLM_API_KEY`, а не из исходников. Внешние адреса и внешние перенаправления запрещены. Генератор не скачивает и не запускает LLM самостоятельно.

В `datasets/HTML_AI/data` сохраняются оригиналы и реальные ответы модели. При неудачной генерации готовые ответы остаются в `generation_cache`, чтобы следующий запуск не повторял работу. Ссылки, изображения и объём текста проверяются автоматически; смысл и факты всё равно нужно проверить вручную. Интервалы изменений вычисляются сравнением оригинала с ответом модели. Близкие письма пока проверяются упрощённо: нормализация пробелов, чисел и проверка хешей не заменяют полноценный поиск похожих кампаний.

Модель, калибровка и отчёт сохраняются в `models/html_classifier.json`, `models/html_calibration.json` и `training/reports/html_metrics.json`. Без парного набора рабочая HTML-модель не создаётся. Проценты без обученной модели не подставляются.

```text
python analysis/html_analyze.py письмо.eml --output результат.json
python analysis/html_analyze.py папка_писем --output результаты.json
```

Результат содержит признаки, индекс от 0 до 1, проценты, вердикт и объяснение. Порог можно изменить через `--threshold`. Кроме структурных признаков HTML учитываются характеристики видимого текста и плотность тегов; намеренные искусственные различия между plain-text и HTML не используются как признак. Интервалы `html_ai_evidence` показывают элементы, участвующие в расчёте признаков; это не точная символьная локализация ИИ-правок. Если в письме нет HTML, возвращается статус `no_html`. Повреждённое письмо не останавливает пакетную обработку.

## CatBoost

```text
python training/build_table.py
python training/train_boosting.py
python analysis/boosting_analyze.py письмо.eml --output результат.json
```

После подготовки HTML-пар можно собрать общий набор:

```text
python training/build_table.py --dataset datasets/PASTED/data datasets/HTML_AI/data
python training/train_boosting.py
```

Таблица содержит исходные признаки, а не готовую оценку старой модели: иначе её обучающие данные могли бы попасть в тест нового классификатора. Пары и дополнительные версии остаются в одной группе. Веса компенсируют число вариантов. Порог и калибровка подбираются на validation, test используется только для итоговых метрик.

Сейчас это CatBoost по доступным признакам, а не готовый ансамбль всех четырёх моделей из плана. На PASTED обучается только текстовая часть. Для HTML-признаков нужны как минимум 20 обучающих групп с HTML в обоих классах. Для объединения нейросетевых оценок и изображений нужен общий размеченный набор и оценки, полученные без утечки данных. Отсутствующие блоки указаны в JSON, их результаты не выдумываются.

Модель CatBoost сохраняется в JSON согласно ТЗ. Рядом находятся `catboost_metadata.json` и `catboost_calibration.json`; они связаны хешем модели. В объяснение входят три наиболее заметных вклада SHAP. Фактические F1, ROC-AUC и FPR находятся в `reports/catboost_metrics.json`; поле `meets_quality_target` показывает, достигнуты ли пороги 0,70 / 0,70 / 0,20. Достижение метрик на текстовом наборе не означает готовность системы на реальной почте.

## Проверка кода

```text
python tests/test_models.py
```

Для запуска всех автоматических тестов, включая загрузку писем через API, установи дополнение `web` и выполни `python -m unittest discover -s tests -p "test_*.py"`.

Тесты проверяют некорректные ссылки, отсутствие модели, калибровку, пересечение групп, локальность API и сквозное обучение с загрузкой JSON-моделей. Ручные тестовые пары существуют только во временной папке и не используются для обучения рабочей модели. Их метрики не считаются качеством проекта.

## Первый этап расширенного обучения на RTX 3060

Сначала переведи проект на Python 3.12 и установи подходящие сборки PyTorch и torchvision с CUDA по https://pytorch.org/get-started/locally/. Затем установи дополнения:

```text
python -m pip install -e ".[web,training,neural,vision]"
python -c "import torch; print(torch.cuda.is_available())"
```

Вначале подготовь ограниченный набор. Без аргументов скрипт выводит только список доступных датасетов.

```text
python scripts/prepare_training_data.py
python scripts/prepare_training_data.py --source starter
```

Оригиналы и разметка сохраняются в `datasets/training_sources`. Revisions, число примеров по классам и хеши находятся в manifest.json. Загрузка потоковая, выбранные строки или изображения сохраняются на диск. `--limit` задаёт лимит одного набора, `--full` разрешает полный проход. NTIRE загружается из отдельных файлов по спискам официальных шардов. Его просмотрщик Hugging Face ограничен, поэтому большой загрузке должна предшествовать проверка небольшого лимита. Для нового набора выбирай новый `--output-dir`.

### Почта на разных языках

```text
python scripts/build_mail_dataset.py --fetch --sources-only --languages ru en --months 2009-October 2009-November
python scripts/build_mail_dataset.py --languages ru en --months 2009-October 2009-November --limit 100 --output datasets/Multilingual/full
```

Текущая пилотная выборка `datasets/Multilingual/data` содержит 27 русских и 40 английских пар (134 EML). Из неё исключены 13 пар, в которых различия сводились к пробелам или регистру. Ручная проверка содержания ещё нужна.

Скрипт извлекает человеческие тексты из архивов Ubuntu до 2020 года, удаляет адреса, ссылки и цитаты, затем формирует пары с реальными локальными правками Qwen. Латинский алфавит в публичной рассылке сам по себе не гарантирует язык, поэтому требуется проверка выборки. Пары и близкие темы остаются в одном разбиении. Для большего числа пар добавь месяцы и языки. Архивы доступны по адресу https://lists.ubuntu.com/archives/ubuntu-ru/ и на соседних языковых списках. Перед внешним распространением проверяются условия источника. Сгенерированные пары требуют проверки смысла и фактов.

### Независимый набор для итоговой модели

До обучения базовых моделей отдели часть изображений и писем. Например, `--images-per-class 150` оставит резерв картинок обоих классов для каждого разбиения. Для большого набора писем значение можно увеличить, чтобы каждой группе достались два отдельных изображения.

```text
python scripts/prepare_fusion_data.py --reserve-images datasets/training_sources/tiny_genimage --output datasets/images_split --images-per-class 150
python scripts/prepare_fusion_data.py --dataset datasets/HTML_AI/data_v2 datasets/Multilingual/data --output datasets/mail_split --images datasets/images_split/fusion
```

В `datasets/mail_split/base` находятся письма для базовых моделей, `base_html` и `base_text` выделяют данные соответствующих блоков. Итоговый набор `fusion` используется только для итоговой модели. Не передавай его в обучение базовых моделей.

### Полное дообучение весов

Три команды ниже запускаются последовательно на одной RTX 3060 или независимо в Colab на открытых датасетах. Реальные письма куратора обрабатываются в локальном контуре. Для первого этапа используем XLM-RoBERTa-base и ResNet18 без LoRA, с FP16 на CUDA и накоплением градиентов.

```text
python training/train_deep.py multilingual --dataset datasets/training_sources/llmtrace --email datasets/PASTED/data datasets/mail_split/base_text --epochs 3
python training/train_deep.py spans --dataset datasets/training_sources/llmtrace_spans --email datasets/mail_split/base_text --epochs 3
python training/train_deep.py image_net --dataset datasets/images_split/base --epochs 5 --batch-size 16 --lr 0.0001
```

Тренировочные веса, состояние AdamW и текущая позиция шага сохраняются в `models/<task>/checkpoint-training.pt`. Повтори ту же команду с `--resume`, чтобы продолжить прерванное обучение. Количество эпох, состав данных и остальные параметры должны совпадать. Для следующего отдельного этапа можно указать путь предыдущей модели через `--model` и другую папку `--output`, сохранив старые результаты. Совместное обучение на части старых и новых данных помогает сравнивать версии.

### Классические модели и FastDetector

```text
python analysis/text_analyze.py
python analysis/html_analyze.py --train --dataset datasets/mail_split/base_html
python analysis/image_analyze.py --train --dataset datasets/images_split/base
python training/build_table.py --dataset datasets/PASTED/data datasets/mail_split/base
python training/train_boosting.py
python training/build_neural_table.py --dataset datasets/PASTED/data datasets/mail_split/base
python training/train_neural_boosting.py
python training/train_neural_boosting.py --without-neural
```

Для FastDetector пересчитываются признаки фиксированных Qwen, его код и веса остаются прежними. Новый кэш `training/data/fast_cache` сохраняет оценки по текстам между запусками. Полный проход выполняется без `--limit`. Отдельный тест `tests/evaluate_neural.py` подбирает калибровку на validation. При обновлении отчёта `neural_fast.json` сохрани его калибровку в `models/fast_calibration.json` с теми же названиями моделей.

### Итоговый CatBoost и проверка

```text
python training/train_fusion.py --dataset datasets/mail_split/fusion
python analysis/email_analyze.py письмо.eml --neural --learned
python training/evaluate_project.py
python training/evaluate_project.py --case "datasets/Кейс_1/AI_generated_emails"
```

Итоговая модель использует калиброванные оценки доступных блоков и признаки наличия сигнала. Проверяется пересечение групп с обучающими выборками базовых моделей; если изменились базовые модели, итоговая калибровка должна быть пересчитана. Метрики и ROC-кривые сохраняются в `training/reports`, полные индивидуальные отчёты по кейсу в `training/data/case_reports`. Неразмеченный кейс используется для проверки покрытия и времени обработки. Данные и тяжёлые веса сохраняются локально, параметры модели и результаты экспериментов отдельно.
