# sts-cv-test: подготовка данных и YOLO-эксперимент с TensorBoard

Детекция транспорта и пешеходов (11 классов) на мини-выборке `test_data/traffic_v5_mini/`:
валидация и исправление YOLO-разметки, воспроизводимое разбиение train/val/test,
обучение Ultralytics YOLO с логированием в локальный TensorBoard.

## Установка (чистое окружение)

Нужен Python 3.10–3.13(проверено на 3.13.2).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 1. Подготовка данных

```bash
python -m src.prepare_dataset \
  --input test_data/traffic_v5_mini \
  --output data/processed \
  --seed 42
```

Что делает команда (исходные файлы не меняются):

| Проблема | Действие |
|---|---|
| битое изображение | исключается |
| нет `.txt` | **исключается** (не считается «пустым фоном», нужна доразметка) |
| неверное число полей / не число | строка удаляется |
| неизвестный id класса (вне 0..10) | строка удаляется |
| бокс выходит за границы кадра | бокс обрезается по границе |
| нулевой размер, дубликат | строка удаляется |

Результат:

```text
data/processed/{images,labels}/{train,val,test}/, dataset.yaml
reports/dataset_report.md    # статистика, список исправлений и исключённых изображений
reports/issues.csv           # все найденные проблемы построчно
reports/samples/<split>/     # изображения с нарисованными боксами
reports/manifest.sha256      # хеши обработанных файлов
```

Проверка целостности: `cd data/processed && sha256sum -c ../../reports/manifest.sha256`.

Только проверка без записи: `python -m src.validate_labels --input test_data/traffic_v5_mini`.

### Доразметка

10 изображений исходной выборки не имели `.txt`. Они были размечены вручную в CVAT
(импорт в формате Ultralytics YOLO Detection 1.0, экспорт обратно), результат лежит в
`test_data/traffic_v5_mini_annotated/` (оригинал `test_data/traffic_v5_mini/` не изменялся).
После экспорта разметка повторно проверена `python -m src.validate_labels`, порядок классов
сверен с `classes.txt`. Файлы для импорта в CVAT создаются командой `python -m src.export_for_cvat`.

### Правила разметки

- Размечаются все чётко видимые объекты 11 классов, бокс по видимой части объекта.
- Человек на скейтборде, сидящие на лавочке и стоящие у стены люди: `pedestrian` (бокс по человеку, без доски).
- Велосипедист: два бокса, `bicycle` на велосипед и `pedestrian` на человека; боксы могут перекрываться.
- Очень мелкие или почти полностью закрытые объекты не размечаются (единое правило для всех изображений).
- Объекты без подходящего класса (например, трамвай) не размечаются.

## 2. Эксперимент

Dry-run (проверка конфига и датасета, создание папки запуска; обучение не выполняется):

```bash
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run
```

Короткое обучение (несколько эпох, параметры в `configs/yolo.yaml`; при первом запуске
Ultralytics скачивает предобученные веса `yolov8n.pt`, нужен интернет):

```bash
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml
# переопределение: --epochs 5 --device 0 --name my-run --seed 1
```

Каждый запуск создаёт `runs/<name>_<YYYYmmdd-HHMMSS>_<git-sha>/`:

```text
config.snapshot.yaml   # итоговый конфиг
run_meta.json          # git-коммит, dirty-флаг, хеш датасета, версии python/ultralytics/torch
tb/                    # события TensorBoard
weights/               # last.pt, best.pt и checkpoint каждой эпохи (save_period)
test_eval/             # оценка лучшей модели на test-сплите
```

## 3. TensorBoard

```bash
tensorboard --logdir runs
```

Состав логов:

| Вкладка | Теги |
|---|---|
| Scalars | `train/box_loss`, `train/cls_loss`, `train/dfl_loss`; `val/box_loss`, `val/cls_loss`, `val/dfl_loss`; `val/precision`, `val/recall`, `val/mAP50`, `val/mAP50-95`; `lr/pg0..2`; после обучения `test/precision`, `test/recall`, `test/mAP50`, `test/mAP50-95` |
| Text | `config/yaml` (параметры), `config/meta` (git-коммит, хеш датасета, версии библиотек, аргументы запуска) |
| Images | `confusion_matrix/*` (абсолютная и нормализованная), `curves/*` (results, PR/F1/P/R), `val_labels/*` и `val_predictions/*` (сетки валидации), `predictions/val_*` (предсказания на val-изображениях) |

## Тесты

```bash
pytest -q
```

## Структура

Каталоги: `src/` (код), `configs/` (конфиг эксперимента), `tests/`, `reports/`, `runs/`, `data/`, `test_data/`.

## Ограничения

- Выборка очень маленькая (30 размеченных изображений), разбиение случайное, не стратифицированное:
  часть классов отсутствует в val/test, поэтому mAP по ним не определён. Класс `bicycle` не имеет ни одного бокса.
- Метрики короткого обучения не показательны; цель — воспроизводимость и корректность пайплайна.
