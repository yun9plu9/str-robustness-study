# Модели и веса

Сравниваются пять готовых STR-моделей без дополнительного обучения. Первые четыре используются через STRHub, SVTRv2-S — через OpenOCR.

## Реализации

| Реализация | Локальный commit, зафиксированный после эксперимента | Лицензия кода |
|---|---|---|
| [PARSeq/STRHub](https://github.com/baudm/parseq) | `1902db043c029a7e03a3818c616c06600af574be` | Большая часть Apache-2.0; CRNN — MIT, ABINet — BSD согласно README репозитория |
| [OpenOCR](https://github.com/Topdu/OpenOCR) | `7573a6a7527deae9012a7e0721ecc6f0fb5c3a61` | Apache-2.0 |

Лицензии сторонних реализаций не определяют автоматически условия распространения всех весов. Исходные реализации, веса и конфигурации не включены в этот репозиторий.

Локальные репозитории можно получить отдельно (в новом рабочем каталоге):

```bash
git clone https://github.com/baudm/parseq.git models/parseq
git -C models/parseq checkout 1902db043c029a7e03a3818c616c06600af574be

git clone https://github.com/Topdu/OpenOCR.git models/OpenOCR
git -C models/OpenOCR checkout 7573a6a7527deae9012a7e0721ecc6f0fb5c3a61
```

Зафиксированные commit отражают состояние локальных сторонних репозиториев после эксперимента. Они не являются доказанным точным снимком удалённого GPU-окружения.

## Контрольные точки

Файлы первых четырёх моделей доступны через [STRHub, релиз v1.0.0](https://github.com/baudm/parseq/releases/tag/v1.0.0). Для SVTRv2-S используется соответствующий checkpoint и его конфигурация из [OpenOCR SVTRv2](https://github.com/Topdu/OpenOCR/blob/main/docs/svtrv2.md).

Имена файлов относительно `models/weights/` и SHA-256, зафиксированные при эксперименте:

| Модель | Файл | SHA-256 |
|---|---|---|
| CRNN | `hub/checkpoints/crnn-679d0e31.pt` | `679d0e315af22d813c6d5a86287ee5705a9a8dfe37378349359442b8b8953264` |
| TRBA | `hub/checkpoints/trba-cfaed284.pt` | `cfaed2844cbb0f1547b8789f4d75c3220225f62fcfa556752582c65634bbc9bd` |
| ABINet | `hub/checkpoints/abinet-1d1e373e.pt` | `1d1e373e6d08bde09500a015436b87ae0f4c9bbd844c8c4fc7a8d9e3628325a7` |
| PARSeq | `hub/checkpoints/parseq-bb5792a6.pt` | `bb5792a68e367476abca029cbf8699abc805f3d3dc7e57aae45c8ec4f7b7cd00` |
| SVTRv2-S | `svtrv2-s/best.pth` | `4c4e21c8eabd7a38519d9f10d6ffa286d470a07b1a8976109fe2b995a9414970` |

Для SVTRv2-S также необходим `models/weights/svtrv2-s/config.yml`, соответствующий использованному checkpoint.

Проверка контрольной суммы загруженного файла в Windows:

```powershell
Get-FileHash models/weights/hub/checkpoints/parseq-bb5792a6.pt -Algorithm SHA256
```

Для установки зависимостей сторонних реализаций используйте их собственные инструкции в зафиксированных версиях. Корневой `requirements.txt` относится только к локальному анализу, не к GPU-инференсу.

## Источники

- [CRNN — Shi et al.](https://arxiv.org/abs/1507.05717)
- [TRBA и унификация STR-сравнений — Baek et al.](https://arxiv.org/abs/1904.01906)
- [ABINet — Fang et al.](https://arxiv.org/abs/2103.06495)
- [PARSeq — Bautista & Atienza](https://arxiv.org/abs/2207.06966)
- [SVTRv2 — Du et al.](https://arxiv.org/abs/2411.15858)
