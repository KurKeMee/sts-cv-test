# data/

- `raw/` — сюда можно положить исходные данные (в git не попадает).
- `processed/` — результат `python -m src.prepare_dataset` (в git не попадает, восстанавливается командой из корневого README и проверяется по `reports/manifest.sha256`).

Исходная мини-выборка лежит в `test_data/traffic_v5_mini/` и никогда не изменяется.
