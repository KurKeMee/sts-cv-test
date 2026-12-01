# Отчёт по данным

Источник: `test_data/traffic_v5_mini` (не изменяется) · seed: `42` · доли val/test: 0.15/0.15

## 1. Что было во входных данных

| Статус | Изображений |
|---|---|
| Всего изображений | 40 |
| Разметка корректна (после исправлений) | 30 |
| Пустой `.txt` (фон) | 0 |
| **Нет `.txt` — требуется разметка** | 10 |
| Все строки невалидны — нужна ручная проверка | 0 |
| Битые изображения | 0 |

## 2. Найденные проблемы

| Тип | Действие | Кол-во |
|---|---|---|
| `missing_label` | excluded | 10 |
| `out_of_range` | fixed | 4 |
| `unknown_class` | dropped | 2 |

### Исправленные и удалённые строки

- `Снимок экрана от 2023-06-05 16-05-35.png` — **out_of_range** (fixed): line 17: '1 0.860350 0.991313 0.089519 0.119080' -> clipped to '1 0.860350 0.965886 0.089519 0.068227'
- `Снимок экрана от 2023-06-05 16-05-35.png` — **out_of_range** (fixed): line 37: '10 0.606925 0.996346 0.015982 0.066306' -> clipped to '10 0.606925 0.981596 0.015982 0.036807'
- `Снимок экрана от 2023-06-07 16-42-06.png` — **unknown_class** (dropped): line 34: '11 0.433097 0.302263 0.025123 0.104526' (class 11, valid 0..10)
- `Снимок экрана от 2023-06-07 16-42-06.png` — **unknown_class** (dropped): line 41: '11 0.451393 0.127694 0.008192 0.033405' (class 11, valid 0..10)
- `Снимок экрана от 2023-06-08 11-38-52.png` — **out_of_range** (fixed): line 1: '9 0.597885 0.649775 0.200890 0.880681' -> clipped to '9 0.597885 0.604717 0.200890 0.790566'
- `Снимок экрана от 2023-06-08 11-38-52.png` — **out_of_range** (fixed): line 2: '8 0.288781 0.019144 0.055648 0.086086' -> clipped to '8 0.288781 0.031093 0.055648 0.062187'

## 3. Исключены из train/val/test

Для этих изображений нельзя считать отсутствие разметки признаком «объектов нет», поэтому они не попали в выборки. Их нужно доразметить (например, в CVAT) и повторно запустить подготовку данных.

- `0 - 2025-04-16 16-59-56-449_00009570.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `000000012993.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `000000137491.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `000000403134.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `000000566364.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `102_9aug202317009.png` — unlabeled: no .txt file; objects may be present, needs annotation
- `1649839828.0003297.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `Licoil_wide_1213.png` — unlabeled: no .txt file; objects may be present, needs annotation
- `Screenshot_112.jpg` — unlabeled: no .txt file; objects may be present, needs annotation
- `screenshot_1760.png` — unlabeled: no .txt file; objects may be present, needs annotation

## 4. Разбиение

| Split | Изображений | Боксов |
|---|---|---|
| train | 20 | 378 |
| val | 5 | 115 |
| test | 5 | 214 |

### Боксов по классам

| id | Класс | train | val | test |
|---|---|---|---|---|
| 0 | bicycle | 0 | 0 | 0 |
| 1 | car | 215 | 97 | 121 |
| 2 | motorcycle | 9 | 1 | 0 |
| 3 | bus | 6 | 1 | 11 |
| 4 | truck | 15 | 4 | 6 |
| 5 | lorry | 1 | 0 | 1 |
| 6 | trailer | 3 | 4 | 1 |
| 7 | police | 6 | 1 | 4 |
| 8 | ambulance | 11 | 0 | 0 |
| 9 | fire_truck | 7 | 0 | 1 |
| 10 | pedestrian | 105 | 7 | 69 |

> Внимание: выборка маленькая, а разбиение случайное (не стратифицированное). В val/test нет примеров части классов, метрики по ним не определены: val: bicycle, val: lorry, val: ambulance, val: fire_truck, test: bicycle, test: motorcycle, test: ambulance

## 5. Артефакты

- Визуализация боксов: `reports/samples/<split>/` (30 файлов)
- Манифест: `reports/manifest.sha256` (61 файлов), проверка: `cd data/processed && sha256sum -c ../../reports/manifest.sha256`
- Полный список проблем: `reports/issues.csv`
