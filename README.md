# Анализ электронных писем

Программа извлекает признаки ИИ-правок из писем в формате EML.

- `analysis` — парсер и анализаторы текста, HTML и признаков письма.
- `training` — подготовка таблицы, обучение CatBoost и отчёты.
- `scripts` — загрузка датасетов и подготовка пар HTML-писем.
- `tests` — проверка кода, сравнение пары писем и оценка нейросетевого блока.
- `models` — сохранённые модели и калибровки.
- `datasets` — локальные датасеты и сведения об источниках.
- `info` — план и материалы проекта.
- `web` — форма загрузки писем и API.

## Установка

Команды запускаются из корня проекта в виртуальном окружении CPython. На Windows проверялся CPython 3.12. Для установки по группам нужен pip 25.1 или новее.

```text
python -m pip install --upgrade "pip>=25.1"
python -m pip install -e ".[web]"
```

В `pyproject.toml` указаны метаданные проекта, зависимости и система сборки setuptools. Обычные зависимости устанавливаются автоматически. Дополнения `web`, `training`, `neural` и `vision` нужны для соответствующих режимов. Группа `dev` содержит инструмент сборки. Старый способ с `--group web` заменён на установку дополнения `.[web]`.

Команда `email-analysis письмо.eml` доступна после установки пакета. Прежние команды `python analysis/email_analyze.py` также поддерживаются.

## Установка датасетов

```text
python scripts/download_datasets.py
```

Загрузчик подготавливает PASTED, SpamAssassin и небольшую выборку Tiny-GenImage. Для установки только нужного набора укажи `--datasets pasted`, `--datasets spamassassin` или `--datasets genimage`. Повторный запуск использует готовые данные с теми же параметрами.

Дополнительные датасеты из Hugging Face настраиваются через `python scripts/prepare_training_data.py`. Без аргументов команда только показывает список. Параметр `--source starter` загружает ограниченные выборки для первого этапа. Большие наборы запрашиваются отдельно.

Кейс куратора находится локально в `datasets/Кейс_1`. Внутри лежат инструкция и каталог писем `AI_generated_emails`. Папка `datasets` исключена из Git.

## Анализ письма и изображений

~~~text
python analysis/email_analyze.py письмо.eml --output результат.json
python analysis/image_analyze.py изображение.jpg
python analysis/image_analyze.py --train
~~~

Анализатор читает вложенные и встроенные картинки, в том числе CID и `data:image`. Для каждой картинки он показывает оценку, вклад признаков, доступные сведения EXIF и найденные QR-коды. Внешние картинки учитываются отдельно, ссылки из письма и QR-кодов не открываются. Ошибка чтения одной картинки сохраняется в её результате.

В общем JSON блок `overall` учитывает максимальную оценку изображения с весом 0,2. Вес можно задать через `--image-weight`, значение `0` оставляет оценку CatBoost. Для письма только с картинками используется порог модели изображений. Смешанная оценка экспериментальная. Метрики в [отчёте](training/reports/image_metrics.json) относятся к Tiny-GenImage. Для оценки качества на почтовых вложениях нужна отдельная разметка.

## Веб-интерфейс и архив писем

```text
python web/app.py
python analysis/email_analyze.py "datasets/Кейс_1/AI_generated_emails" --output case_report.json
```

После запуска веб-интерфейс открыт на `http://127.0.0.1:8000`. Можно выбрать или перетащить до 40 писем EML либо один ZIP до 64 МиБ. В отчёте можно отфильтровать письма, найти нужное по теме или имени файла и открыть причины оценки. Кнопка «Скачать JSON» сохраняет весь отчёт.

API принимает `POST /api/analyze` с `multipart/form-data`. Для пачки поле `files` передаётся несколько раз. Ответ содержит `total`, `analyzed`, `errors` и `results`.

```text
curl -F "files=@first.eml" -F "files=@second.eml" http://127.0.0.1:8000/api/analyze
```

В распакованном кейсе письма имеют расширение `.eml`, поэтому его можно передать анализатору как каталог. Для других ZIP поддерживаются вложенный архив и письма без расширения.

## Запуск в Docker

```text
docker compose up --build web
```

Форма открывается на `http://127.0.0.1:8000`. Для GPU с NVIDIA есть отдельный профиль `docker compose --profile gpu up --build gpu` на порту 8001. Подробные шаги установки, запуска и сохранения отчётов собраны в [инструкции по Docker](DOCKER.md).

Для анализа каталога через консоль можно подключить папку писем только для чтения и передать команду контейнеру:

```text
docker compose run --rm -v "<путь к письмам>:/mail:ro" web python analysis/email_analyze.py /mail
```

Образ запускается от непривилегированного пользователя и содержит базовый анализ и веб-интерфейс. Датасеты и веса Qwen загружаются отдельно для локальной работы. GitHub Actions запускает тесты на Windows и Linux. На Linux также проверяется загрузка EML через Docker.

## Проверка нейросетевого анализа

Текущий детектор использует Qwen2.5-1.5B и Qwen2.5-1.5B-Instruct. При наличии CUDA вычисления идут на GPU. Для Windows с NVIDIA сначала установи подходящую сборку PyTorch по [инструкции](https://pytorch.org/get-started/locally/), затем установи группы из проекта. Скрипты проверки и сборки таблицы ищут PASTED в `/content/datasets/PASTED/data` для Colab и в `datasets/PASTED/data` на ПК.

~~~text
python -m pip install -e ".[neural,training]"
python tests/evaluate_neural.py --output training/reports/neural_fast.json --plot training/reports/neural_fast.png
python analysis/neural_analyze.py письмо.eml --calibration training/reports/neural_fast.json
~~~

Проверка сохраняет полные пары писем. Порог и калибровка подбираются на validation, итоговые метрики считаются на test. Для отдельных писем с `--calibration` выводятся процент и вердикт. Если текста недостаточно, оценка остаётся пустой. Отчёт `neural_roberta.json` относится к предыдущей конфигурации.

## CatBoost с нейросетевыми признаками

~~~text
python training/build_neural_table.py --limit 12
python training/train_neural_boosting.py
python training/train_neural_boosting.py --without-neural
python analysis/boosting_analyze.py письмо.eml --models models/neural
~~~

Обе модели CatBoost обучаются на одной таблице. Модель в `models/neural` использует признаки FastDetector, а `models/comparison` служит для сравнения по текстовым признакам. Сохранённые версии обучены в пробном прогоне на 36 группах PASTED, по 12 на каждое разбиение. Результаты обеих моделей ниже целевых метрик в ТЗ. На большой выборке расчёт признаков лучше запускать с CUDA. Оценка изображений выводится отдельно от CatBoost и учитывается в блоке `overall`. Подготовка HTML-пар и обучение основного CatBoost описаны в [инструкции](training/README.md).

[Отчёт раннего эксперимента](training/reports/archive/neural_before_roberta.png) относится к предыдущей версии нейросетевого анализа.

## Расширенное обучение

Для многоязычного анализа и локализации фрагментов подготовлены XLM-RoBERTa, для изображений ResNet18. Веса этих моделей создаются отдельными командами. Общий CatBoost обучается на зарезервированных письмах, не использованных для обучения базовых моделей. Подробные команды, этапы и сохранение checkpoint описаны в [инструкции](training/README.md).

Текущие метрики доступны в [сводке](training/reports/check/saved_models.md), подробный JSON и графики ROC находятся рядом. Повторная проверка уже сохранённых моделей: `python training/evaluate_project.py`. Проверка полного кейса и сохранение JSON по каждому письму: `python training/evaluate_project.py --case "datasets/Кейс_1/AI_generated_emails"`.
