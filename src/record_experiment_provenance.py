import json
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/gpu_full_v2"
MAN = ROOT / "results/manifests"
BENCH = ROOT / "results/benchmarks"
RESEARCH = ROOT / "research"

RESEARCH.mkdir(exist_ok=True)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def write_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

audit = read(RUN / "final_audit.json")
config = read(RUN / "config.json")
benchmark = read(RUN / "gpu_benchmark.json")
summary = read(RUN / "summary.json")
smoke = read(BENCH / "gpu_smoke_test.json")
dataset_audit = read(MAN / "dataset_audit.json")
alphabets = read(MAN / "model_alphabets.json")
checkpoints = read(MAN / "checkpoint_hashes.json")

assert audit["status"] == "ok"
assert audit["total_predictions"] == 168375
assert audit["images"] == 33675
assert audit["chunks"] == 132

print("SOURCE_REPORTS_OK")

# Checkpoint verification

for relative, expected in checkpoints.items():
    path = ROOT / "models/weights" / relative

    assert path.stat().st_size == expected["size_bytes"]
    assert sha(path) == expected["sha256"]

print("CHECKPOINT_HASHES_OK")

# Repository versions

repositories = {}

for name in ("parseq", "OpenOCR"):
    repo = ROOT / "models" / name

    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True
    ).stdout.strip()

    status = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True
    ).stdout.strip()

    repositories[name] = {
        "commit": commit,
        "working_tree_clean": not bool(status),
        "status": status
    }

    print(f"{name}: {commit}")

# Local Python environment

freeze = subprocess.run(
    [
        str(ROOT / ".venv/Scripts/python.exe"),
        "-m", "pip", "freeze"
    ],
    capture_output=True,
    text=True,
    check=True
).stdout

(MAN / "pip_freeze_local_final.txt").write_text(
    freeze, encoding="utf-8"
)

# Source file checksums

sources = {
    str(path.relative_to(ROOT)).replace("\\", "/"): sha(path)
    for path in sorted((ROOT / "src").glob("*.py"))
}

# Result file checksums

artifacts = {}

for path in sorted(RUN.rglob("*")):
    if path.is_file():
        artifacts[
            str(path.relative_to(ROOT)).replace("\\", "/")
        ] = {
            "sha256": sha(path),
            "size_bytes": path.stat().st_size
        }

print("ARTIFACT_HASHES_OK")

# Reproducibility manifest

manifest = {
    "created_at": datetime.now().astimezone().isoformat(),
    "experiment_config": config,
    "repositories_local": repositories,
    "checkpoints": checkpoints,
    "source_files": sources,
    "result_files": artifacts,
    "local_environment": {
        "pip_freeze": "results/manifests/pip_freeze_local_final.txt"
    },
    "gpu_environment": {
        "device": config["device"],
        "python": config["python"],
        "torch": config["torch"],
        "cuda": config["cuda"],
        "precision": config["precision"],
        "full_pip_freeze_available": False
    },
    "normalization": alphabets,
    "dataset_audit": dataset_audit,
    "final_audit": {
        "status": audit["status"],
        "images": audit["images"],
        "pairs": audit["pairs"],
        "chunks": audit["chunks"],
        "total_predictions": audit["total_predictions"]
    },
    "limitations": [
        "Full GPU pip freeze was not captured in the run configuration.",
        "Local repository commits are recorded after the experiment.",
        "CPU and GPU pilot predictions are not identical in all cases.",
        "Batch equivalence was checked on a finite pilot sample.",
        "Exact byte duplicate checks do not exclude training/test leakage.",
        "Annotation correctness is not independently established."
    ]
}

write_json(
    MAN / "experiment_reproducibility.json",
    manifest
)

print("REPRODUCIBILITY_MANIFEST_OK")

# Stage 02 report

report = [
    "# 02. Экспериментальный пайплайн и пилотный прогон",
    "",
    f"Дата завершения: {datetime.now():%d.%m.%Y}",
    "",
    "Статус: завершён.",
    "",
    "## 1. Цель этапа",
    "",
    "Реализовать воспроизводимый экспериментальный пайплайн "
    "для сравнительного исследования устойчивости моделей "
    "распознавания текста в естественной среде.",
    "",
    "## 2. Подготовка данных",
    "",
    "Выполнен аудит датасетов SVTP, OST, LSTR, TextZoom "
    "и выбранных подмножеств Union14M.",
    "",
    "- Проверено 33 739 изображений, включая 60 дополнительных LSTR.",
    "- Основной набор до исключений: 33 679 изображений.",
    "- Допущено к основному эксперименту: 33 675 изображений.",
    "- Исключено четыре изображения с пустой разметкой.",
    f"- Количество пар: {audit['pairs']}.",
    "- Проверены идентификаторы, доступность изображений, "
    "декодирование и согласованность парной разметки.",
    "",
    "Отчёт: `results/manifests/dataset_audit.json`.",
    "",
    "## 3. Модели",
    "",
    "| Модель | Роль в исследовании |",
    "|---|---|",
    "| CRNN | Базовая модель |",
    "| TRBA | Геометрическая коррекция и attention |",
    "| ABINet | Использование языкового контекста |",
    "| PARSeq | Авторегрессионное контекстное распознавание |",
    "| SVTRv2-S | Современная модель с CTC-декодированием |",
    "",
    "Все модели используют готовые веса. "
    "Дополнительное обучение и настройка весов не выполнялись.",
    "",
    "Для SVTRv2-S использован CTC-режим без GTC "
    "при инференсе.",
    "",
    "## 4. Протокол оценки",
    "",
    f"Идентификатор: `{config['protocol']}`.",
    "",
    "Используется общий алфавит из 68 символов: "
    "26 латинских букв, 10 цифр и 32 знака ASCII-пунктуации.",
    "",
    "Регистр игнорируется. Пробелы и неподдерживаемые "
    "символы исключаются при нормализации. "
    "Исходные тексты сохраняются.",
    "",
    "- WA: доля полностью правильно распознанных слов.",
    "- CER: суммарное расстояние Левенштейна, "
    "делённое на суммарную длину эталонных текстов.",
    "- NED: среднее нормализованное расстояние Левенштейна.",
    "",
    "Для парных изображений сохраняются общие идентификаторы, "
    "позволяющие оценивать изменение качества при деградации.",
    "",
    "## 5. Реализация пайплайна",
    "",
    "| Компонент | Назначение |",
    "|---|---|",
    "| `src/audit_datasets.py` | Аудит данных |",
    "| `src/pipeline_core.py` | Загрузчики, метрики, манифесты |",
    "| `src/adapters.py` | CPU-адаптеры моделей |",
    "| `src/adapters_gpu.py` | GPU-адаптеры моделей |",
    "| `src/evaluate.py` | Запуск оценивания на CPU |",
    "| `src/run_pilot.py` | Пилотный эксперимент |",
    "| `src/benchmark_threads.py` | Подбор числа потоков |",
    "| `src/benchmark_batches.py` | Подбор размера пакета CPU |",
    "| `model_evaluation.ipynb` | GPU-эксперимент |",
    "| `src/audit_gpu_results.py` | Итоговая проверка результатов |",
    "",
    "## 6. Пилотный эксперимент",
    "",
    "Расширенная пилотная выборка содержит 165 изображений "
    "и охватывает все основные подмножества данных.",
    "",
    "Дополнительно включены примеры со знаками пунктуации.",
    "",
    "На CPU успешно получено 825 предсказаний.",
    "",
    "Пилотная выборка предназначена для технической проверки, "
    "а не для окончательных научных выводов.",
    "",
    "## 7. Оптимизация CPU",
    "",
    "Проверены различные числа вычислительных потоков "
    "и размеры пакетов.",
    "",
    "| Модель | Потоки | Размер пакета | Скорость, изобр./с |",
    "|---|---:|---:|---:|",
    "| CRNN | 8 | 32 | 119.03 |",
    "| TRBA | 4 | 8 | 17.26 |",
    "| ABINet | 6 | 16 | 7.10 |",
    "| PARSeq | 6 | 8 | 8.59 |",
    "| SVTRv2-S | 8 | 1 | 10.99 |",
    "",
    "Оценка чистого вычислительного времени полного "
    "CPU-эксперимента: около 3.88 часа.",
    "",
    "## 8. GPU-окружение и оптимизация",
    "",
    f"- GPU: {config['device']}.",
    f"- Python: {config['python']}.",
    f"- PyTorch: {config['torch']}.",
    f"- CUDA: {config['cuda']}.",
    f"- Точность: {config['precision']}.",
    "",
    "Все пять моделей успешно прошли проверку на GPU.",
    "",
    "| Модель | Размер пакета | Скорость, изобр./с | "
    "Расхождения CPU/GPU |",
    "|---|---:|---:|---:|"
]

for name, result in benchmark.items():
    selected = result["selected"]
    comparison = result["cpu_comparison"]

    report.append(
        f"| {name} | {selected['batch_size']} | "
        f"{selected['images_per_second']:.2f} | "
        f"{comparison['raw_differences']}/165 |"
    )

report.extend([
    "",
    "Размеры пакетов выбраны по скорости при условии "
    "совпадения предсказаний с одиночным GPU-режимом "
    "на пилотной выборке.",
    "",
    "Подбор не использовал показатели качества распознавания.",
    "",
    "## 9. Досрочное выполнение основного эксперимента",
    "",
    "В связи с доступностью облачного GPU основной "
    "вычислительный эксперимент выполнен до формального "
    "закрытия второго этапа.",
    "",
    "Каждое изображение загружалось один раз для всех моделей. "
    "LMDB-файлы кешировались на локальном диске Colab.",
    "",
    "Результаты сохранялись блоками по 256 изображений "
    "на Google Drive с проверкой контрольных сумм.",
    "",
    f"- Обработано изображений: {audit['images']}.",
    f"- Сохранено блоков: {audit['chunks']}.",
    f"- Получено предсказаний: {audit['total_predictions']}.",
    "- Ошибок выполнения: 0.",
    "",
    "| Модель | WA, % | CER, % | NED, % |",
    "|---|---:|---:|---:|"
])

for name, metrics in summary.items():
    report.append(
        f"| {name} | {metrics['wa']*100:.2f} | "
        f"{metrics['cer']*100:.2f} | "
        f"{metrics['ned']*100:.2f} |"
    )

report.extend([
    "",
    "Эти агрегированные результаты не заменяют анализ "
    "устойчивости по отдельным факторам сложности.",
    "",
    "## 10. Итоговая проверка",
    "",
    "После переноса результатов на локальный компьютер "
    "выполнен независимый от инференса аудит.",
    "",
    "- Проверены все 132 блока.",
    "- Проверены все 168 375 предсказаний.",
    "- Подтверждено отсутствие дубликатов записей.",
    "- Подтверждено соответствие исходному манифесту.",
    "- Повторно рассчитаны метрики.",
    "- Подтверждено совпадение итоговых показателей.",
    "",
    "Отчёт: `results/gpu_full_v2/final_audit.json`.",
    "",
    "## 11. Ограничения",
    "",
    "- Четыре из 825 пилотных предсказаний различаются "
    "между CPU и GPU. Точная причина не установлена.",
    "- Основной эксперимент целиком выполнен на GPU.",
    "- Совпадение пакетного и одиночного режимов "
    "проверено на ограниченной выборке.",
    "- Полный список версий библиотек GPU-среды "
    "не сохранён в конфигурации запуска.",
    "- Контрольные суммы исходных репозиториев "
    "зафиксированы локально после эксперимента.",
    "- Проверка точных дубликатов не исключает пересечения "
    "обучающих и тестовых данных.",
    "- Нормализация не обеспечивает оценку полного "
    "многоязычного распознавания.",
    "- Возможны несовпадения пунктуации на изображениях "
    "и в эталонной разметке.",
    "",
    "## 12. Воспроизводимость",
    "",
    "Технический паспорт:",
    "",
    "`results/manifests/experiment_reproducibility.json`",
    "",
    "Содержит параметры эксперимента, контрольные суммы "
    "весов, исходного кода и файлов результатов, "
    "версии репозиториев и доступные сведения об окружении.",
    "",
    "## 13. Критерии завершения этапа",
    "",
    "- [x] Датасеты проверены.",
    "- [x] Загрузчики реализованы.",
    "- [x] Метрики реализованы и протестированы.",
    "- [x] Все пять моделей интегрированы.",
    "- [x] Пилотный эксперимент завершён.",
    "- [x] Вычислительные параметры подобраны.",
    "- [x] Предсказания сохранены.",
    "- [x] Итоговый аудит пройден.",
    "- [x] Документация сформирована.",
    "",
    "## 14. Следующий этап",
    "",
    "Формальное закрытие основного эксперимента, "
    "проверка полноты исследовательских задач и переход "
    "к анализу сохранённых предсказаний.",
    "",
    "Повторный основной инференс не требуется."
])

target = RESEARCH / (
    "02_Экспериментальный_пайплайн_и_пилотный_прогон.md"
)

target.write_text(
    "\n".join(report) + "\n",
    encoding="utf-8"
)

print("STAGE_02_REPORT_OK")

print("\n=== GENERATED FILES ===")
print(MAN / "experiment_reproducibility.json")
print(MAN / "pip_freeze_local_final.txt")
print(target)

print("\nSTAGE_02_COMPLETE")
