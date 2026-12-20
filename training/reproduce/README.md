# Воспроизведение прогонов DW-1 на RTX 3060

## Рабочий режим и файлы на ПК

Базовые правила по абзацам используются при запуске веб-приложения из репозитория. Базовые веса XLM-R и ResNet18 на ПК лежат в `Z:/DW1/baseline/models`. Проверенный комплект для запуска из консоли находится в `Z:/DW1/stage4/combined`. Архив эксперимента находится в `Z:/DW1/stage4/combined-experimental`. Исходные данные лежат в `D:/NSU_Project_Email_Analysis/datasets`, переданный архив — в `D:/DW1-transfer`. Отчёт о восстановлении содержит контрольные суммы комплекта и результат Кейс_1. [Отчёт](../reports/rtx3060-restored/README.md)

## Среда и базовое обучение

Команды выполняются в PowerShell из корня проекта. На RTX 3060 использованы Python 3.13.7 и PyTorch 2.11.0+cu128. Версии библиотек зафиксированы в отчёте. Для повторного прогона используется новая папка весов и отчётов. [Среда](../reports/rtx3060-baseline/environment.txt)

```powershell
$py = 'Z:/DW1/venv-win/Scripts/python.exe'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'Z:/DW1/tmp'
$env:TMP = $env:TEMP
$env:HF_HOME = 'Z:/DW1/cache/huggingface'
$env:TORCH_HOME = 'Z:/DW1/cache/torch'
$env:MPLCONFIGDIR = 'Z:/DW1/cache/matplotlib'
$env:MPLBACKEND = 'Agg'
nvidia-smi
& $py -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"

$dwSources = 'datasets/training_sources'
$dwRepeat = 'Z:/DW1/repeat-baseline'
$dwReports = 'training/reports/repeat-baseline'
$dwRevision = 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'

& $py scripts/prepare_fusion_data.py --reserve-images "$dwSources/tiny_genimage" --output "$dwRepeat/image-split" --images-per-class 32
& $py training/train_deep.py multilingual --dataset "$dwSources/llmtrace" --output "$dwRepeat/models" --reports $dwReports --epochs 3 --batch-size 4 --accumulate 4 --max-length 192 --checkpoint-every 50 --revision $dwRevision
& $py training/train_deep.py spans --dataset "$dwSources/llmtrace_spans" --output "$dwRepeat/models" --reports $dwReports --epochs 3 --batch-size 4 --accumulate 4 --max-length 192 --checkpoint-every 50 --revision $dwRevision
& $py training/train_deep.py image_net --dataset "$dwRepeat/image-split/base" --output "$dwRepeat/models" --reports $dwReports --epochs 5 --batch-size 16 --accumulate 1 --lr 0.0001 --checkpoint-every 25
```

Для продолжения прерванного запуска используйте те же параметры с `--resume`. Для воспроизведения опубликованного теста используйте локальные манифесты с исходным разбиением и контрольными суммами. Скрипт `scripts/prepare_training_data.py --source starter --limit 1200 --seed 42` подготавливает новую малую выборку. Выбор записей может зависеть от источника и способа загрузки. Дополнительные способы подготовки лежат в этой папке. Скрипт `import_training_archive.py` принимает путь к полученному архиву и корень проекта.

## Дообучение и оценка

| Прогон | Подготовка | Запуск |
|---|---|---|
| PASTED, Multilingual и HTML | `prepare_splits.py` принимает корень проекта, папку разбиения, резерв изображений и папку отчётов | `train_deep.py` с локальными базовыми весами и параметрами из JSON этапа 2. Для HTML используйте `train_html_stage2.py` и `train_html_local.py` |
| FastDetector и CatBoost | Для FastDetector нужны локальные Qwen2.5 1.5B Base и Instruct | `train_fast.py` принимает корень проекта, рабочую папку этапа, папку разбиения, веса и отчёты |
| Рассылки Ubuntu | `prepare_mail_pairs.py --cache Z:/DW1/stage3/generation` и `prepare_mail_controls.py`. Режимы `--holdout`, `--july` и `--autumn` готовят дополнительные проверки | `train_deep.py` с `--email datasets/stage3/mail`. Параметры и команды калибровки находятся в отчётах этапов 3 и 4 |
| Humanual-Email и SeqXGPT | `fetch_stage4_sources.py`, затем `prepare_business_pairs.py --cache Z:/DW1/stage4/business-cache` и `prepare_seq_documents.py` | `train_deep.py` с `--dataset datasets/stage4/business` или `datasets/stage4/seq`. Для проверки профиля используйте `compare_business.py` и `package_business_profile.py` |
| Расширенная проверка ResNet18 | `prepare_image_reserve.py --cache Z:/DW1/cache/huggingface`, затем та же команда с `--extend` | `train_deep.py image_net` с `--dataset datasets/stage4/vision`. Сравнение порогов выполняет `compare_vision_profiles.py` |

Точные параметры в поле `settings` и результаты проверок сохранены в отчётах. Скрипты в таблице вызываются из корня проекта с префиксом `training/` или `training/reproduce/` по их расположению. [Этап 2](../reports/rtx3060-stage2/README.md) · [Этап 3](../reports/rtx3060-stage3/README.md) · [Этап 4](../reports/rtx3060-stage4/README.md)

Кейс_1 проверяется на ПК через `training/verify_restored_case.py --models Z:/DW1/stage4/combined`. Для проверки совпадения нужен прежний локальный `training/data/rtx3060-baseline-case/summary.json`. Публикуются только счётчики кейса. Каталог сводных метрик проверяется командой `python training/collect_metrics.py --check`.
