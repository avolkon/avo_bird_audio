# Kaggle: Birds Sound Classification (hw2-birds-sound-classification) — raw capture

URL: https://www.kaggle.com/competitions/hw2-birds-sound-classification
Host: StasGC · Community Prediction Competition · Private · License CC BY-NC-SA 4.0 · Custom metric
Captured: 2026-12-20 (UTC+3)

## Overview

StasGC · Community Prediction Competition · Private · a day to go

**Key settings (from competition metadata):**
- Start (enabled): 2026-12-03T12:03:22Z
- **Deadline (close): 2026-12-21T20:59:59Z = 2026-12-21 23:59:59 UTC+3 (Moscow)**
- Private leaderboard release: 2026-12-21T22:00:00Z = 2026-12-22 01:00 UTC+3
- **Max daily submissions: 10**
- **Final (scored) submissions: 2**
- Max team size: 10
- Total solution rows: 792; row id column: row_id; score decimals: 5; higher is better
- Public LB: 32% of test data
- 91 entrants, 70 participants, 70 teams, 709 submissions
- Prizes: Kudos; does not award Points or Medals
- Tags: Custom Metric

Brief description: The goal of this competition is to develop machine learning frameworks capable of Identification Acoustic Species in the Pantanal, South Ame

### Overview
Определите, какие животные слышны на записях из бразильского Пантанала. Нужно обучить модель, которая для каждых 5 секунд записи предсказывает вероятность присутствия каждого из 234 видов: птиц, амфибий, млекопитающих, рептилий и насекомых.

### Description
Пантанал — одно из крупнейших водно-болотных угодий мира, там живут более 650 видов птиц и множество других животных. Следить за ними помогают автономные микрофоны: они пишут звук круглосуточно, но прослушать всё вручную невозможно. Поэтому нужны модели, которые сами находят голоса животных на записи.

В этом задании вы пройдёте весь путь обработки звука: от сырого аудио и спектрограмм до модели и предсказаний.

**В чём сложность**
- Сдвиг домена. Обучающие записи — это короткие клипы, где обычно слышен один вид. Тестовые — минутные записи с микрофонов в природе: с шумом, дождём и несколькими видами сразу.
- Несколько ответов на одно окно. В одном 5-секундном окне может быть несколько видов или ни одного.
- Дисбаланс классов. Для одних видов есть сотни записей, для других единицы.

### Evaluation
Метрика — macro ROC-AUC: ROC-AUC считается отдельно для каждого вида и усредняется. Виды, которых нет в ответах, пропускаются. Случайные или одинаковые предсказания дают около 0.5, идеальные — 1.0.

Для ROC-AUC важен только порядок предсказаний внутри вида, поэтому порог выбирать не нужно: отправляйте вероятности, а не 0 и 1.

**Формат файла**

Для каждого row_id предскажите вероятность присутствия каждого из 234 видов. Одна строка — одно 5-секундное окно.

```
row_id,1161364,116570,1176823,...
BC2026_Test_0001_S08_20250606_030007_5,0.01,0.00,0.12,...
BC2026_Test_0001_S08_20250606_030007_10,0.02,0.00,0.08,...
```

В файле должно быть 792 строки: 66 записей по 12 окон. Набор row_id и столбцов должен совпадать с sample_submission.csv.

**Public и Private**

Примерно треть тестовых записей входит в Public, остальные в Private. Запись целиком относится к одной из частей. Итоговое место определяется по Private, поэтому не подгоняйте модель под Public: проверяйте её на своей валидации. Небольшая часть окон не размечена и не учитывается.

## Data

### Dataset Description
Ваша задача — определить, какие виды (птицы, амфибии, млекопитающие, рептилии, насекомые) слышны на записях, сделанных в бразильском Пантанале.

#### Файлы

**train_audio/** — обучающие данные: короткие записи отдельных звуков птиц, амфибий, рептилий, млекопитающих и насекомых, загруженные пользователями [xeno-canto.org](https://www.xeno-canto.org/) и [iNaturalist](https://www.inaturalist.org). Файлы приведены к частоте 32 кГц (где это было возможно) и формату ogg. Имена имеют вид `[collection][file_id_in_collection].ogg`.

**test_soundscapes/** — 66 тестовых записей по 1 минуте, ogg, 32 кГц. По ним нужно сделать предсказания. Имена имеют вид `BC2026_Test_<file ID>_<site>_<date>_<time in UTC>.ogg`. Например, `BC2026_Test_0001_S08_20250606_030007.ogg` — файл 0001, записан на участке S08 6 июня 2025 года в 03:00 UTC.

**train_soundscapes/** — 10 592 записи **без разметки**, сделанные примерно в тех же местах, что и тестовые. Их можно использовать, например, для псевдоразметки или как фоновый шум при аугментации. Имена устроены так же, но начинаются с `BC2026_Train`.

**train.csv** — метаданные обучающих записей. Самые полезные поля:
- **primary_label**: код вида (код eBird для птиц, идентификатор таксона iNaturalist для остальных). Например https://ebird.org/species/brnowl или https://www.inaturalist.org/taxa/41970. Страницы есть не у всех видов.
- **secondary_labels**: другие виды, которые, по отметкам авторов, слышны на записи. Список может быть неполным.
- **latitude, longitude**: координаты записи. У некоторых птиц есть местные «диалекты», поэтому полезно географическое разнообразие.
- **author**: автор записи.
- **filename**: имя аудиофайла.
- **rating**: качество записи от 1 до 5 по оценкам пользователей Xeno-canto, 0 означает, что оценки нет. У записей iNaturalist оценок нет.
- **collection**: источник записи, `XC` или `iNat`.

**sample_submission.csv** — пример файла с ответами.
- **row_id**: `[имя записи]_[конец окна в секундах]`. Например, окно 00:15–00:20 записи `BC2026_Test_0001_S08_20250606_030007.ogg` имеет row_id `BC2026_Test_0001_S08_20250606_030007_20`.
- **[species_id]**: 234 столбца с кодами видов, в каждом вероятность присутствия вида в этом окне.

**taxonomy.csv** — сведения о видах, в том числе идентификатор iNaturalist и класс (Aves, Amphibia, Mammalia, Insecta, Reptilia). `primary_label` совпадает с названием столбца в файле с ответами.

**recording_location.txt** — общая информация о месте записи.

#### Важно
- Не все виды из обучающих данных встречаются в тесте.
- Для 28 из 234 видов нет ни одной записи в `train_audio`, это в основном сонотипы насекомых вида `47158son16`. **Они не оцениваются**, но столбцы для них в файле нужны: заполните их любым числом, например 0.

### Files summary
- Files: 46211 files (46.2k)
- Size: **16.14 GB**
- Type: ogg, csv, txt
- License: CC BY-NC-SA 4.0
- Data Explorer top level: `test_soundscapes/`, `train_audio/`, `train_soundscapes/`, `recording_location.txt` (204 B), `sample_submission.csv` (792 rows × 235 cols), `taxonomy.csv` (234 × 5), `train.csv` (6.78 MB, 35,549 × 15)
- Audio format: **.ogg, 32 kHz**

recording_location.txt:
```
Pantanal, Mato Grosso do Sul, Brazil, South America

More info: https://en.wikipedia.org/wiki/Pantanal

Coordinates of recorder deployment sites:

Latitude: -16.5 to -21.6
Longitude: -55.9 to -57.6
```

### train.csv (35,549 rows × 15 cols)
Columns: primary_label, secondary_labels, type, latitude, longitude, scientific_name, common_name, class_name, inat_taxon_id, author, license, rating, url, filename, collection

First 5 rows:
```
primary_label,secondary_labels,type,latitude,longitude,scientific_name,common_name,class_name,inat_taxon_id,author,license,rating,url,filename,collection
1161364,[],[],-22.7562,-46.8666,Guyalna cuta,Guyalna cuta,Insecta,1161364,Lucas Barbosa,cc-by-nc,0.0,https://static.inaturalist.org/sounds/1216197.mp3?1727581626,1161364/iNat1216197.ogg,iNat
1161364,[],[],-22.7558,-46.87,Guyalna cuta,Guyalna cuta,Insecta,1161364,Lucas Barbosa,cc-by-nc,0.0,https://static.inaturalist.org/sounds/1114648.mp3?1719714347,1161364/iNat1114648.ogg,iNat
1161364,[],[],-22.7547,-46.8728,Guyalna cuta,Guyalna cuta,Insecta,1161364,Lucas Barbosa,cc-by-nc,0.0,https://static.inaturalist.org/sounds/810195.mp3?1694395513,1161364/iNat810195.ogg,iNat
1161364,[],[],-22.7547,-46.8728,Guyalna cuta,Guyalna cuta,Insecta,1161364,Lucas Barbosa,cc-by-nc,0.0,https://static.inaturalist.org/sounds/818781.mp3?1695610958,1161364/iNat818781.ogg,iNat
1161364,[],[],-22.7426,-46.8985,Guyalna cuta,Guyalna cuta,Insecta,1161364,Lucas Barbosa,cc-by-nc,0.0,https://static.inaturalist.org/sounds/556514.mp3?1667105088,1161364/iNat556514.ogg,iNat
```

### taxonomy.csv (234 rows × 5 cols)
Columns: primary_label, inat_taxon_id, scientific_name, common_name, class_name

First 5 rows:
```
primary_label,inat_taxon_id,scientific_name,common_name,class_name
1161364,1161364,Guyalna cuta,Guyalna cuta,Insecta
116570,116570,Caiman yacare,Southern Spectacled Caiman,Reptilia
1176823,1176823,Leptodactylus luctator,Wrestler Frog,Amphibia
1491113,1491113,Adenomera guarani,Guaraní leaf-litter frog,Amphibia
1595929,1595929,Lysapsus limellum,Uruguay Harlequin Frog,Amphibia
```

### sample_submission.csv (792 rows × 235 cols = row_id + 234 species)
All species columns filled with constant 1/234 ≈ 0.0042735042735042.

First 5 rows (first 6 columns):
```
row_id,1161364,116570,1176823,1491113,1595929
BC2026_Test_0001_S08_20250606_030007_5,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042
BC2026_Test_0001_S08_20250606_030007_10,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042
BC2026_Test_0001_S08_20250606_030007_15,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042
BC2026_Test_0001_S08_20250606_030007_20,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042
BC2026_Test_0001_S08_20250606_030007_25,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042,0.0042735042735042
```

All 235 columns (in order):
```
row_id, 1161364, 116570, 1176823, 1491113, 1595929, 209233, 22930, 22956, 22961, 22967, 22973, 22983, 22985, 23150, 23154, 23158, 23176, 23724, 24279, 24285, 24287, 24321, 244024, 25073, 25092, 25214, 326272, 41970, 43435, 47144, 47158son01, 47158son02, 47158son03, 47158son04, 47158son05, 47158son06, 47158son07, 47158son08, 47158son09, 47158son10, 47158son11, 47158son12, 47158son13, 47158son14, 47158son15, 47158son16, 47158son17, 47158son18, 47158son19, 47158son20, 47158son21, 47158son22, 47158son23, 47158son24, 47158son25, 476521, 516975, 517063, 555123, 555145, 555146, 64898, 65377, 65380, 66971, 67107, 67252, 70711, 738183, 74113, 74580, 760266, ashgre1, astcra1, bafcur1, baffal1, banana, barant1, batbel1, baymac, bbwduc, bcwfin2, bkcdon, bkhpar, blchaw1, blheag1, blttit1, bncfly, bobfly1, brcmar1, brnowl, bucmot4, bucpar, bufpar, bunibi1, burowl, camfli1, chacha1, chbmoc1, chobla1, chvcon1, cibspi1, coffal1, compau, compot1, crbthr1, crebec1, dwatin1, epaori4, eulfly1, fabwre1, fepowl, ficman1, flawar1, fotfly, fusfly1, gilhum1, giwrai1, glteme1, grasal3, greani1, greant1, greela, grekis, grepot1, gretho2, greyel, grfdov1, grhtan1, gycwor1, horscr1, houspa, hyamac1, larela1, lesela1, lesgrf1, limpki, linwoo1, litcuc2, litnig1, mabpar, magant1, magtan2, masgna1, nacnig1, ocecra1, oliwoo1, orbtro3, orwpar, osprey, pabspi1, palhor3, paltan1, phecuc1, picpig2, pirfly1, plasla1, platyr1, plcjay1, pluibi1, purjay1, pvttyr1, ragmac1, rebscy1, recfin1, redjun, relser1, rinkin1, rivwar1, roahaw, rubthr1, rufcac2, rufcas2, rufgna3, rufhor2, rufnig1, ruftho1, ruftof1, rumfly1, ruther1, rutjac1, sabspa1, saffin, saytan1, scadov1, schpar1, scther1, shcfly1, shshaw, shtnig1, sibtan2, smbani, smbtin1, sobcac1, sobtyr1, socfly1, sofspi1, souant1, soulap1, souscr1, spbant3, spispi1, sptnig1, squcuc1, stbwoo2, strcuc1, strher2, strowl1, swthum1, swtman1, tattin1, thlwre1, toctou1, trokin, trsowl, undtin1, varant1, watjac1, wesfie1, wfwduc1, whbant2, whbwar2, whiwoo1, whlspi1, whnjay1, whtdov, whwpic1, y00678, yebcar, yebela1, yecmac, yecpar, yehcar1, yeofly1
```

Local copies of the CSVs: /workspace/avo_bird_audio/kaggle_meta/

## Rules

You have accepted the rules for this competition. Good luck!

### Competition Rules (host, verbatim)
1. Соревнование учебное, проводится в рамках курса. Призов нет.
2. Участвовать можно только с одного аккаунта Kaggle.
3. Число отправок в день и размер команды указаны в настройках соревнования.  (→ 10/day, team size 10)
4. Можно использовать открытые внешние данные и предобученные модели. Укажите их в своём решении.
5. Нельзя использовать разметку тестовых записей.
6. Решение должно воспроизводиться: по запросу преподавателя нужно показать код, которым получен файл с ответами.
7. Делиться кодом и предсказаниями можно только внутри команды или открыто для всех участников.
8. Данные распространяются по лицензии CC BY-NC-SA 4.0: только для некоммерческого использования, с указанием источника.

Plus standard Kaggle Competition Foundational Rules (non-editable) — incl. no hand-labeling of test data, no private sharing outside teams, one account per person.

## Leaderboard (Public, ~32% of test data)

| # | Team | Score | Entries | Last |
|---|------|-------|---------|------|
| 1 | [Deleted] 2877e296-… | 1.00000 | 2 | 4d |
| 2 | Олег | 0.89674 | 18 | 11d |
| 3 | Sergei Efimov | 0.88591 | 16 | 8d |
| 4 | Ksenofontov_123 | 0.88131 | 21 | 8d |
| 5 | Alexey_Teplayakov | 0.88110 | 45 | 6d |
| 6 | Slava | 0.87756 | 26 | 3d |
| 7 | David S | 0.87591 | 9 | 6d |
| 8 | Dzmitry Prychyna | 0.86100 | 19 | 16h |
| 9 | Павел Нагибин | 0.85937 | 11 | 14d |
| 10 | Victoria Zhabinskaya | 0.85283 | 23 | 7d |
| 11 | Natalia G. Pavlova | 0.84787 | 11 | 9d |
| 12 | Nikita Vdovichev | 0.84703 | 7 | 6m |
| 13 | Артем Власов (AV) | 0.84313 | 6 | 4d |
| 14 | Vladimir Shershnev | 0.84144 | 49 | 5d |
| 15 | Artem Liuboshenko | 0.83548 | 9 | 4d |
| 16 | Berilagoth | 0.83319 | 6 | 11d |
| 17 | Max Tsibikov | 0.83001 | 4 | 14d |
| 18 | Olesya Ole | 0.82764 | 10 | 14d |
| 19 | Урамаев Эдуард | 0.82495 | 47 | 3d |
| 20 | rone ror | 0.82474 | 13 | 14d |
| 21 | Andrey Gorelikov | 0.81939 | 13 | 8d |
| 22 | Виталий Шаронов | 0.81530 | 3 | 2h |
| 23 | Ирина Чернова | 0.80672 | 2 | 14d |
| 24 | Sergey Smirnov | 0.80478 | 13 | 9d |
| 25 | Dornapfel | 0.80265 | 15 | 10h |
| 26 | Anton Gubanov | 0.79979 | 8 | 1d |

No explicit Sample Submission / Baseline benchmark entries shown. Rank #1 = 1.00000 with only 2 entries looks anomalous (possible leak/label knowledge) — ignore as target. Realistic targets: top-10 ≈ 0.85–0.90, 0.80–0.85 ≈ ranks 11–25.

## Discussion

"No discussions found" — the forum is empty (no threads from StasGC or anyone, nothing pinned). No host clarifications/errata.

## Account

- Kaggle username: **avolkon** (display name: Анастасия Волконская, profile https://www.kaggle.com/avolkon)
- Rules accepted: yes; team: solo (team "Анастасия Волконская")
