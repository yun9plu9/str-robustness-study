# Данные

Эксперимент использует специализированные тестовые наборы STR. Исходные изображения, LMDB-базы и исходные аннотации в репозиторий не включаются.

## Источники и состав

| Датасет | Использованные части | Принятые записи / пары | Источник |
|---|---|---:|---|
| SVT-P | тест | 645 | [Статья Phan et al.](https://openaccess.thecvf.com/content_iccv_2013/papers/Phan_Recognizing_Text_with_2013_ICCV_paper.pdf), [OpenOCR](https://github.com/Topdu/OpenOCR/blob/main/docs/svtrv2.md) |
| OST | weak + heavy | 4 832 | [VisionLAN](https://github.com/wangyuxin87/VisionLAN#results-on-ost-datasets), [OpenOCR](https://github.com/Topdu/OpenOCR/blob/main/docs/svtrv2.md) |
| LSTR | well-lit и low-light test | 6 588 пар | [Карточка датасета](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset), [статья](https://arxiv.org/abs/2604.23685) |
| TextZoom | easy, medium, hard | 4 371 пара | [TextZoom](https://github.com/WenjiaWang0312/TextZoom), [статья](https://arxiv.org/abs/2005.03341) |
| Union14M | curve, multi-orient., artistic, salient | 6 280 | [Union14M](https://github.com/Mountchicken/Union14M), [OpenOCR](https://github.com/Topdu/OpenOCR/blob/main/docs/svtrv2.md), [статья](https://arxiv.org/abs/2307.08723) |

SVT-P, OST и четыре категории Union14M получены в формате LMDB из набора специализированных тестов, распространяемого OpenOCR. TextZoom содержит реальные пары LR/HR; LSTR содержит пары референсных и синтетически затемнённых изображений.

## Подготовка данных

Разместите скачанные и распакованные файлы в следующей структуре относительно корня проекта:

```text
datasets/
├── OpenOCR/
│   ├── test/SVTP/
│   ├── OST/weak/
│   ├── OST/heavy/
│   ├── u14m/curve/
│   ├── u14m/multi_oriented/
│   ├── u14m/artistic/
│   └── u14m/salient/
├── TextZoom/test/
│   ├── easy/
│   ├── medium/
│   └── hard/
└── LSTR/
    ├── low_light_test/
    ├── well_lit_test/
    ├── test.jsonl
    ├── low_light_test_real/
    └── test_real.jsonl
```

OpenOCR и TextZoom используют LMDB. В каждом поднаборе должны быть доступны данные в исходном формате, без перекодирования изображений или изменения эталонов. Для LSTR используются архивы `low_light_test.zip`, `well_lit_test.zip` и аннотации `test.jsonl`. Структуру вложенности необходимо согласовать с загрузчиками проекта.

Проверка исходных данных:

```bash
python src/audit_datasets.py
```

## Состав экспериментальной выборки

- В основное оценивание включено 33 675 записей изображений.
- Четыре записи с пустой разметкой исключены: две пары TextZoom easy.
- ESTR (60 реальных ночных изображений LSTR) не входит в основную выборку. Файлы этого поднабора необходимы для полного аудита и подготовки манифестов.
- Парные сравнения: 6 588 пар LSTR и 4 371 пара TextZoom (easy — 1 617, medium — 1 411, hard — 1 343).
- OST weak и heavy — разные изображения, а не парные версии одной надписи.

Дубликаты по точному совпадению байтов не обнаружены при аудите. Эта проверка не исключает производных изображений, повторяющихся сцен и пересечений с обучающими выборками моделей.

## Условия использования и ссылки

Права на исходные данные остаются у их правообладателей. Датасеты получают из указанных источников; данный репозиторий не является их зеркалом.

- **LSTR:** в [карточке набора на Hugging Face](https://huggingface.co/datasets/lumimusta/Low-light_Scene_Text_Dataset) заявлена лицензия MIT. Исходные изображения имеют собственное происхождение.
- **Union14M:** [перечень исходных датасетов и их лицензий](https://github.com/Mountchicken/Union14M/blob/main/docs/source_dataset.md); лицензия кода репозитория не заменяет условия исходных данных.
- **SVT-P, OST и TextZoom:** использовать условия оригинальных источников, указанных в таблице; на просмотренных страницах наборов отдельные условия распространения сформулированы не полностью.

При использовании данных следует цитировать соответствующие научные публикации.
