# EDA метаданных соревнования Kaggle: hw2-birds-sound-classification

**Проект:** avo_bird_audio (ДЗ № 2). **Дата:** 2026-12-20 (МСК).
**Источник:** файлы `kaggle_meta/train.csv`, `kaggle_meta/taxonomy.csv`, `kaggle_meta/sample_submission.csv`, скачанные со страницы Data соревнования (сами файлы в git не коммитятся). **Аудиофайлы** (`train_audio/`, `test_soundscapes/`, `train_soundscapes/`) не выгружались, поэтому длительности записей здесь не анализируются.
**Скрипт:** `/workspace/bird_eda/meta_eda.py` (pandas; все числа ниже получены этим скриптом).

## 0. Главное

| Факт | Значение |
|---|---|
| `train.csv` | 35 549 записей, 206 видов `primary_label` |
| Записей на вид | min 1, p10 6, медиана 125, среднее 172,6, p90 477, max 499 |
| Редкие и частые виды | < 5 записей — 14 видов; < 10 — 25; < 20 — 36; > 100 — 123 |
| Сокращение «не более 100 на вид» | 15 443 записи |
| `author` | 4 017 уникальных значений; пропусков нет; `Unknown` — 1 253 записи (все iNat) |
| Виды от одного автора | 4 вида, у каждого по 1 записи: `116570`, `23150`, `23724`, `516975` |
| `secondary_labels` | непустые у 4 372 строк (12,3 %); ни один из 28 видов без записей в них не встречается |
| 28 видов без обучающих записей | 25 сонотипов насекомых `47158son01`…`47158son25` и 3 амфибии (`1491113`, `25073`, `517063`) |
| `sample_submission.csv` | 792 строки = 66 записей × 12 окон (`_5`…`_60`); 234 столбца видов совпадают с `taxonomy.csv` и по составу, и по порядку |

## 1. Размеры и столбцы

| Файл                  |   Строк |   Столбцов | Столбцы                                                                                                                                                                 |
|:----------------------|--------:|-----------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| train.csv             |   35549 |         15 | primary_label, secondary_labels, type, latitude, longitude, scientific_name, common_name, class_name, inat_taxon_id, author, license, rating, url, filename, collection |
| taxonomy.csv          |     234 |          5 | primary_label, inat_taxon_id, scientific_name, common_name, class_name                                                                                                  |
| sample_submission.csv |     792 |        235 | row_id + 234 столбца видов                                                                                                                                              |

Пропуски (NaN) в `train.csv`: 0; пустых строк: 0. Повторных `filename`: 0.

## 2. train.csv: записи по видам (`primary_label`)

- Всего строк: **35549**; уникальных `primary_label`: **206** (ожидалось 206).

|   min |   p10 |   медиана |   среднее |   p90 |   max |
|------:|------:|----------:|----------:|------:|------:|
|     1 |     6 |       125 |     172.6 |   477 |   499 |

| Условие                      |   Видов |
|:-----------------------------|--------:|
| меньше 5 записей             |      14 |
| меньше 10 записей            |      25 |
| меньше 20 записей            |      36 |
| больше 100 записей           |     123 |
| больше или равно 100 записей |     124 |

- Сокращённый набор «не более 100 на вид» (ТЗ Практикума): **15443** записей из 35549 (43.4%).

Виды с менее чем 10 записями:

| primary_label   |   записей | class_name   | scientific_name             |   авторов |
|:----------------|----------:|:-------------|:----------------------------|----------:|
| 516975          |         1 | Mammalia     | Sapajus cay                 |         1 |
| 116570          |         1 | Reptilia     | Caiman yacare               |         1 |
| 23724           |         1 | Amphibia     | Phyllomedusa sauvagii       |         1 |
| 23150           |         1 | Amphibia     | Physalaemus centralis       |         1 |
| 70711           |         2 | Amphibia     | Leptodactylus macrosternum  |         2 |
| 24321           |         2 | Amphibia     | Scinax acuminatus           |         2 |
| 209233          |         2 | Mammalia     | Equus caballus              |         2 |
| 25214           |         3 | Amphibia     | Dermatonotus muelleri       |         2 |
| 74580           |         3 | Mammalia     | Mico melanurus              |         3 |
| 476521          |         3 | Amphibia     | Physalaemus nattereri       |         3 |
| 555123          |         3 | Amphibia     | Boana lundii                |         3 |
| 64898           |         3 | Amphibia     | Ameerega picta              |         3 |
| sptnig1         |         3 | Aves         | Antiurus maculicaudus       |         3 |
| 23176           |         4 | Amphibia     | Pseudopaludicola mystacalis |         4 |
| 738183          |         5 | Mammalia     | Plecturocebus pallescens    |         4 |
| 1595929         |         5 | Amphibia     | Lysapsus limellum           |         3 |
| 23154           |         5 | Amphibia     | Physalaemus albifrons       |         3 |
| 66971           |         5 | Amphibia     | Pseudis platensis           |         3 |
| 22985           |         6 | Amphibia     | Leptodactylus petersii      |         5 |
| 22930           |         6 | Amphibia     | Leptodactylus syphax        |         6 |
| 22961           |         6 | Amphibia     | Leptodactylus podicipinus   |         6 |
| 67252           |         6 | Amphibia     | Trachycephalus typhonius    |         6 |
| 760266          |         7 | Insecta      | Prionacris erosa            |         3 |
| 22967           |         8 | Amphibia     | Leptodactylus elenae        |         6 |
| 555145          |         9 | Amphibia     | Boana punctata              |         9 |

## 3. author

- Уникальных значений `author`: **4017** (включая литерал `Unknown`: 1253 записей, 3.5%). Пропусков и пустых строк: 0.
- `Unknown` по коллекциям: iNat: 1253.
- Авторов ровно с одной записью: 2227.

- Варианты написания: у 335 записей в `author` есть пробелы по краям; после обрезки и схлопывания пробелов уникальных авторов 4010, без учёта регистра — 3997 (сырых значений 4017). При группировке по автору варианты написания одного автора могут попасть в разные части.
- Имён авторов, встречающихся и в XC, и в iNat: 54.

| author                     |   записей |   видов | доля   |
|:---------------------------|----------:|--------:|:-------|
| JAYRSON ARAUJO DE OLIVEIRA |      2874 |     155 | 8.1%   |
| Unknown                    |      1253 |     152 | 3.5%   |
| Jeremy Minns               |      1007 |     143 | 2.8%   |
| Dante Buzzetti             |       959 |     154 | 2.7%   |
| Fernando Igor de Godoy     |       777 |     146 | 2.2%   |
| Richard E. Webster         |       641 |     104 | 1.8%   |
| GABRIEL LEITE              |       588 |     159 | 1.7%   |
| Niels Krabbe               |       570 |     108 | 1.6%   |
| Jerome Fischer             |       518 |      98 | 1.5%   |
| Eduardo Luis Beltrocco     |       458 |      52 | 1.3%   |

- Видов, у которых все записи от одного автора: **4** из 206 (116570, 23150, 23724, 516975).
- Видов, записанных только `Unknown`: 1; видов с одним автором без учёта `Unknown`: 3.
- Видов, у которых не больше 2 авторов: 8.
- Видов, у которых не больше 3 авторов: 17.
- Видов, у которых не больше 5 авторов: 21.

Распределение числа авторов на вид: min 1, медиана 62.5, среднее 81.7, max 347.

- Доля записей вида, сделанных его самым частым автором: медиана 12.9%; видов, где один автор дал больше половины записей: 8.

**Следствие для разбиения (проектный вывод):** есть виды с единственным автором — при разбиении по авторам они целиком попадут в одну часть; литерал `Unknown` объединяет 1253 записей разных, по сути, неизвестных авторов в одну группу: если считать его одним автором, все эти записи попадут в одну часть; если считать каждую отдельной, возможна утечка. Решение — в техдизайне.

## 4. secondary_labels

- Строк с непустыми `secondary_labels`: **4372** из 35549 (12.3%); пустых (`[]`): 31177.
- Среднее число вторичных видов на строку с непустыми метками: 1.70; максимум: 15.

- Уникальных видов во вторичных метках: 161; из них вне `taxonomy.csv`: 0.
- Из **28** видов без обучающих записей (`primary_label`) во вторичных метках встречаются: **0**. То есть вторичные метки не дают размеченных примеров для этих видов.

Самые частые вторичные метки: `grekis` — 624, `whtdov` — 468, `undtin1` — 315, `yecpar` — 226, `rufhor2` — 225, `saffin` — 183, `picpig2` — 172, `trokin` — 171, `soulap1` — 154, `grasal3` — 151.

## 5. class_name, collection, rating, координаты

| class_name   |   видов в taxonomy |   записей в train |   видов без записей |
|:-------------|-------------------:|------------------:|--------------------:|
| Aves         |                162 |             34799 |                   0 |
| Amphibia     |                 35 |               451 |                   3 |
| Insecta      |                 28 |               199 |                  25 |
| Mammalia     |                  8 |                99 |                   0 |
| Reptilia     |                  1 |                 1 |                   0 |

| collection   |   записей | доля   |   авторов |   видов |   rating = 0 |
|:-------------|----------:|:-------|----------:|--------:|-------------:|
| XC           |     23043 | 64.8%  |      1230 |     185 |          343 |
| iNat         |     12506 | 35.2%  |      2841 |     206 |        12506 |

|   rating |   записей | доля   |
|---------:|----------:|:-------|
|      0   |     12849 | 36.1%  |
|      0.5 |        22 | 0.1%   |
|      1   |       147 | 0.4%   |
|      1.5 |       120 | 0.3%   |
|      2   |       598 | 1.7%   |
|      2.5 |       518 | 1.5%   |
|      3   |      2738 | 7.7%   |
|      3.5 |      1509 | 4.2%   |
|      4   |      8018 | 22.6%  |
|      4.5 |      2185 | 6.1%   |
|      5   |      6845 | 19.3%  |

- Среди XC (23043 записей): rating = 0 у 343; rating меньше 3 (и больше 0) у 1405; rating ≥ 4 у 17048.

- Пропуски координат: `latitude` — 0, `longitude` — 0; нулевые пары (0, 0): 0.
- Диапазон `latitude`: от -54.86 до 69.58; `longitude`: от -159.66 до 175.32.
- Записей внутри прямоугольника участков записи Пантанала из `recording_location.txt` (широта −16,5…−21,6, долгота −55,9…−57,6): 847 (2.4%).
- Лицензии (топ): by-nc-sa: 22843, cc-by-nc: 9651, cc-by: 2202, cc0: 290, cc-by-nc-sa: 249, by-sa: 200.

## 6. Виды из taxonomy.csv без записей в train.csv (28)

По классам: Insecta: 25, Amphibia: 3.

| primary_label   | scientific_name      | common_name                      | class_name   |
|:----------------|:---------------------|:---------------------------------|:-------------|
| 1491113         | Adenomera guarani    | Guaraní leaf-litter frog         | Amphibia     |
| 25073           | Chiasmocleis mehelyi | Chiasmocleis mehelyi             | Amphibia     |
| 47158son01      | Insect son01         | Insect sonotype01                | Insecta      |
| 47158son02      | Insect son02         | Insect sonotype02                | Insecta      |
| 47158son03      | Insect son03         | Insect sonotype03                | Insecta      |
| 47158son04      | Insect son04         | Insect sonotype04                | Insecta      |
| 47158son05      | Insect son05         | Insect sonotype05                | Insecta      |
| 47158son06      | Insect son06         | Insect sonotype06                | Insecta      |
| 47158son07      | Insect son07         | Insect sonotype07                | Insecta      |
| 47158son08      | Insect son08         | Insect sonotype08                | Insecta      |
| 47158son09      | Insect son09         | Insect sonotype09                | Insecta      |
| 47158son10      | Insect son10         | Insect sonotype10                | Insecta      |
| 47158son11      | Insect son11         | Insect sonotype11                | Insecta      |
| 47158son12      | Insect son12         | Insect sonotype12                | Insecta      |
| 47158son13      | Insect son13         | Insect sonotype13                | Insecta      |
| 47158son14      | Insect son14         | Insect sonotype14                | Insecta      |
| 47158son15      | Insect son15         | Insect sonotype15                | Insecta      |
| 47158son16      | Insect son16         | Insect sonotype16                | Insecta      |
| 47158son17      | Insect son17         | Insect sonotype17                | Insecta      |
| 47158son18      | Insect son18         | Insect sonotype18                | Insecta      |
| 47158son19      | Insect son19         | Insect sonotype19                | Insecta      |
| 47158son20      | Insect son20         | Insect sonotype20                | Insecta      |
| 47158son21      | Insect son21         | Insect sonotype21                | Insecta      |
| 47158son22      | Insect son22         | Insect sonotype22                | Insecta      |
| 47158son23      | Insect son23         | Insect sonotype23                | Insecta      |
| 47158son24      | Insect son24         | Insect sonotype24                | Insecta      |
| 47158son25      | Insect son25         | Insect sonotype25                | Insecta      |
| 517063          | Pithecopus azureus   | Southern Orange-legged Leaf Frog | Amphibia     |

- Видов `primary_label` из `train.csv`, которых нет в `taxonomy.csv`: 0.

## 7. sample_submission.csv

- Строк: **792**; уникальных записей: **66**; окон на запись: min 12, max 12.
- Концы окон (секунды): [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60].
- У каждой записи ровно окна `_5`…`_60` с шагом 5: да.
- Имя записи соответствует шаблону `BC2026_Test_<ID>_<site>_<date>_<time>`: да; пример `row_id`: `BC2026_Test_0001_S08_20250606_030007_5`.
- Участки (`site`): S03: 2, S08: 5, S09: 5, S13: 2, S15: 4, S18: 2, S19: 3, S22: 40, S23: 3 (число уникальных записей).
- Столбцов видов: 234; совпадают с `taxonomy.csv` как множество: да; совпадают и порядок: да.
- Значения: min 0.004274, max 0.004274; все равны 1/234 ≈ 0.004274: да; NaN: 0.

