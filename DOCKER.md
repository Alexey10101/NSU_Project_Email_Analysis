# Запуск проекта в Docker

Docker упаковывает Python, библиотеки и код приложения в образ. Контейнер запускает этот образ в изолированном окружении. Dockerfile описывает сборку образа, `compose.yaml` задаёт параметры запуска, порты и подключённые каталоги. Модели в `models` подключаются только для чтения. Исходные письма остаются на компьютере, куда разрешено их поместить.

## Windows

1. Установи Docker Desktop с поддержкой WSL 2 по [официальной инструкции](https://docs.docker.com/desktop/setup/install/windows-install/).
2. Запусти Docker Desktop и дождись запуска Linux engine.
3. Открой PowerShell в корне проекта.

```powershell
docker version
docker compose config
docker compose up --build web
```

Открой `http://127.0.0.1:8000`. Первая сборка скачивает базовый образ Python и библиотеки. Повторная сборка использует кэш Docker. Датасеты в образ не входят, для обычного анализа достаточно сохранённых моделей.

В другом окне PowerShell можно проверить состояние:

```powershell
docker compose ps
docker compose logs -f web
Invoke-RestMethod http://127.0.0.1:8000/health
```

При завершении работы выполни `docker compose down`. Образ и постоянные тома остаются на диске.

## Linux и macOS

Установи Docker Engine с Compose на Linux или Docker Desktop на macOS. Команды запуска те же. CPU-профиль рассчитан на обычный анализ без CUDA. При использовании ARM-системы совместимость бинарных зависимостей следует проверить отдельно.

## GPU на домашнем ПК

На Windows с NVIDIA нужен актуальный драйвер и Docker Desktop с Linux/WSL 2. На Linux нужен NVIDIA Container Toolkit. Сначала проверь `nvidia-smi` на хосте, затем запусти:

```powershell
docker compose --profile gpu build gpu
docker compose --profile gpu run --rm gpu python -c "import torch; print(torch.cuda.is_available())"
docker compose --profile gpu up gpu
```

В профиле GPU устанавливается PyTorch из CUDA-индекса. По умолчанию используется `cu128`, при необходимости индекс можно переопределить параметром сборки `TORCH_INDEX_URL`. Веса Qwen скачиваются при первом нейросетевом анализе и сохраняются в отдельном томе `huggingface`. Docker не обучает модели автоматически. При наличии сохранённых дообученных моделей в `models` GPU-профиль использует их в анализе. Без весов соответствующие оценки будут отсутствовать.

Веб-интерфейс GPU работает на `http://127.0.0.1:8001`. Обычный профиль может работать одновременно на порту 8000. Для GPU-профиля желательно запускать только один тяжёлый анализ за раз.

Пример остановки обоих профилей: `docker compose --profile gpu down`.

Источник: [GPU в Docker Compose](https://docs.docker.com/compose/how-tos/gpu-support/), [PyTorch](https://pytorch.org/get-started/locally/).

## Анализ каталога и сохранение JSON

Пример для PowerShell. Создай каталог для отчётов, затем подключи исходные EML только для чтения:

```powershell
$mail = (Resolve-Path "datasets/Кейс_1/AI_generated_emails").Path
New-Item -ItemType Directory -Force reports | Out-Null
$output = (Resolve-Path reports).Path
docker compose run --rm -v "${mail}:/mail:ro" -v "${output}:/output" web python analysis/email_analyze.py /mail --output /output/case.json
```

Для нейросетевого режима используй `docker compose --profile gpu run` и сервис `gpu`, добавив `--neural --learned` к команде Python. При первом запуске загрузка весов и анализ могут занять время. Входные файлы не изменяются. JSON остаётся в папке `reports`.

## Что находится внутри

- `Dockerfile` содержит общую стадию с базовыми библиотеками и два целевых образа `cpu` и `gpu`.
- `compose.yaml` ограничивает веб-порты локальным адресом 127.0.0.1 и задаёт постоянные тома.
- `USER app` запускает приложение от пользователя без прав root.
- `/health` проверяет возможность загрузки базовых моделей. Для тяжёлых нейросетей отдельная проверка CUDA приведена выше.
- `.dockerignore` исключает датасеты, виртуальное окружение, кэш и большие веса из контекста сборки.

## Типичные проблемы

- Если Docker не подключается к engine, проверь, что Docker Desktop запущен, и повтори `docker version`.
- Если порт занят, останови предыдущий контейнер или измени левую часть порта в compose.yaml.
- Если CUDA недоступна, проверь драйвер NVIDIA и тест с `torch.cuda.is_available()`.
- Если оценки отсутствуют, проверь наличие обученной модели и её калибровки. Отсутствие оценки выводится в JSON.
