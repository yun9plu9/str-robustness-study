# Запуск и воспроизводимость

Репозиторий содержит код, экспериментальные ноутбуки, агрегированные результаты и графики. Исходные данные, веса, сторонние реализации, большие предсказания, SQLite и внутренние отчёты аудитов находятся за пределами Git.

Существуют три уровня воспроизведения:

1. Изучение опубликованных таблиц и графиков (достаточно репозитория).
2. Повторный анализ исходных предсказаний (потребуются дополнительные входные файлы, GPU не нужен).
3. Повторный запуск распознавания (требуются данные, модели, веса и вычислительное окружение).

## 1. Окружение

Создайте отдельное виртуальное окружение и установите зависимости анализа:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

`requirements.txt` фиксирует версии основных библиотек анализа, используемые для анализа результатов. Это не полный lock-файл исходного окружения, и установка в новой среде отдельно не проверялась.

Для инференса необходимо дополнительно установить PyTorch и зависимости STRHub/OpenOCR по инструкциям соответствующих версий (см. [модели](../models/README.md)). Для сопоставимости результатов учитывайте версии библиотек и вычислительную конфигурацию.

Параметры основного GPU-прогона из сохранённого технического паспорта:

| Параметр | Значение |
|---|---|
| Устройство | Tesla T4 |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cu130 |
| CUDA | 13.0 |
| Точность | FP32 |
| Размер блока сохранения | 256 изображений |

Полный GPU freeze не сохранён. Локальные commit сторонних репозиториев и контрольные суммы весов предоставлены в [описании моделей](../models/README.md); это сведения о проверенной локальной копии, а не утверждение о точном удалённом окружении. Для сравнения CPU/GPU четырёх случаев из 825 пилотных предсказаний обнаружены расхождения.

## 2. Изучение результатов без исходных данных

Основные таблицы:

- [Метрики по категориям](../results/benchmark/factor_metrics.csv)
- [Общая оценка моделей](../results/benchmark/overall_metrics.csv)
- [Парные потери WA](../results/benchmark/paired_degradation.csv)
- [Статистические сравнения](../results/statistical_analysis/statistics/pairwise_comparisons.csv)
- [Целевые статистические тесты](../results/statistical_analysis/final_statistics/targeted_statistical_tests.csv)
- [Режимы PARSeq](../results/parseq_modes/factor_metrics.csv)

Графики доступны в каталогах `results/benchmark/figures/`, `results/statistical_analysis/figures/` и `results/diagnostics/`.

## 3. Повторный анализ сохранённых предсказаний

### Входные файлы

Для повторного расчёта основной статистики требуется полный комплект следующих локальных файлов:

```text
results/
├── manifests/
│   └── samples_main_eligible.jsonl
├── gpu_full_v2/
│   ├── crnn/predictions.jsonl
│   ├── trba/predictions.jsonl
│   ├── abinet/predictions.jsonl
│   ├── parseq/predictions.jsonl
│   └── svtrv2-s/predictions.jsonl
└── parseq_modes/
    ├── nar/predictions.jsonl
    ├── ar/predictions.jsonl
    └── ar_refine/predictions.jsonl
```

Последний файл — референсный экспорт PARSeq, идентичный по контрольной сумме основному предсказанию PARSeq. Для построения базы учитываются только два дополнительных режима, без удвоения референсных предсказаний.

Потребуется также сохранённый комплект агрегатов и диагностических файлов PARSeq для `src/analyze_parseq_modes.py`. Для анализа пиксельных свойств, яркости и генерации примеров нужны исходные изображения.

Повторную обработку выполняйте **в отдельной рабочей копии**, чтобы сохранить опубликованные результаты: повторная генерация результатов, отчётов и графиков может изменить их байты даже при совпадении численных значений.

### Основные агрегаты и графики

Из корня отдельной рабочей копии:

```bash
python src/analyze_results.py
python src/plot_results.py
python src/analyze_parseq_modes.py
python src/analyze_efficiency.py
```

Результаты сохраняются в `results/benchmark/`. Скрипт анализа эффективности строит графики по ранее измеренным значениям пропускной способности, а не запускает новые измерения.

### Статистический анализ

```bash
python src/analysis/build_analysis_db.py
python src/analysis/statistical_comparisons.py
python src/analysis/analyze_degradation.py
python src/analysis/analyze_complementarity.py
python src/analysis/analyze_character_errors.py
python src/analysis/analyze_decoding.py
python src/analysis/final_statistical_checks.py
```

База и аналитические результаты сохраняются в `results/statistical_analysis/`.

При наличии исходных изображений и необходимых локальных артефактов выполняются дополнительная диагностика и построение итоговых визуализаций:

```bash
python src/analysis/generate_visual_examples.py
python src/analysis/analyze_annotation_quality.py
python src/analysis/analyze_brightness.py
python src/analysis/generate_final_figures.py
python src/diagnostics/analyze_low_light_sensitivity.py
python src/diagnostics/analyze_decoding_error_patterns.py
```

Графики и результаты дополнительных исследований сохраняются в `results/diagnostics/`. Полный запуск из чистого клона отдельно не проверялся.

## 4. Полный эксперимент с инференсом

### Подготовка данных и весов

Получите исходные датасеты и разместите их в структурах из [описания данных](../datasets/README.md). Для воспроизведения также необходимы обе сторонние реализации и пять контрольных точек из [описания моделей](../models/README.md).

В новом рабочем проекте запустите аудит и подготовку манифестов:

```bash
python src/audit_datasets.py
python src/pipeline_core.py
```

`pipeline_core.py` формирует `results/manifests/samples_all.jsonl`, `samples_main_eligible.jsonl`, `samples_pilot.jsonl`, сводку данных и контрольные суммы весов. Ожидается 33 675 пригодных записей основной выборки и 150 первоначальных пилотных записей. Seed для формирования пилота — 42.

Расширение пилота (до 165 изображений) и CPU-проверка всех пяти моделей:

```bash
python src/run_pilot.py
```

Ожидаемый объём расширенного пилота — 825 записей предсказаний. Этот пилот предназначен для технической проверки, а не для окончательных научных выводов.

### Пример отдельной CPU-оценки

```bash
python src/evaluate.py --model crnn --manifest results/manifests/samples_pilot_extended.jsonl --run-id cpu_pilot_reproduction --threads 6 --batch-size 1
```

`--model`: `crnn`, `trba`, `abinet`, `parseq`, `svtrv2-s`. Для SVTRv2-S в этой реализации поддерживается размер пакета 1. Выходы записываются в `results/predictions/<run-id>/<model>/`; используйте новый идентификатор прогона для независимого повторения.

Локальные измерения скорости выполнялись с помощью `src/benchmark_threads.py` и `src/benchmark_batches.py`. Параметры этих скриптов можно посмотреть через `--help` в установленном модельном окружении.

### Основное GPU-оценивание

1. Подготовьте отдельную копию проекта на Google Drive вместе с данными, весами, исходными реализациями, кодом и манифестами. В исходных ноутбуках используется корень `/content/drive/MyDrive/STR_research`.
2. В Google Colab выберите GPU и откройте [model_evaluation.ipynb](../notebooks/model_evaluation.ipynb).
3. Проверьте ячейки подключения Drive, установки зависимостей и все значения `ROOT`, если расположение проекта отличается.
4. Выполните ячейки подготовки и пилотных проверок, затем основной прогон. Используйте отдельные каталоги для результатов CPU и GPU.
5. В отдельной копии выполните [parseq_decoding.ipynb](../notebooks/parseq_decoding.ipynb) для сравнения режимов NAR, AR и AR + refinement. Ноутбук ожидает результаты основного прогона PARSeq и использует референсные предсказания стандартного режима.

В основной серии использовались размеры GPU-пакетов 32, 64, 64, 64 и 1 для CRNN, TRBA, ABINet, PARSeq и SVTRv2-S соответственно. Пакеты выбирались по скорости с проверкой совпадения предсказаний на конечном пилоте.
