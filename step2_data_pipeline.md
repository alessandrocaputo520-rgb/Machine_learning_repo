# Step 2 — Data Pipeline (FiftyOne, Split Fissi e Dataset PyTorch)

Questo documento riassume tutto ciò che è stato implementato e verificato nello **Step 2** di [implementation_plan.md](implementation_plan.md), in piena aderenza alla Sezione 2 e alla Sezione 4 della proposta di progetto (*Project 2.17 – Automatic Image Colorization*).

---

## 1. Panoramica dei File Creati

| File | Ruolo |
| :--- | :--- |
| [src/data/download_open_images.py](src/data/download_open_images.py) | Acquisizione selettiva da **Open Images V7** tramite **FiftyOne**, filtraggio qualità, bilanciamento delle 5 categorie e generazione griglia di ispezione visiva. |
| [src/data/prepare_splits.py](src/data/prepare_splits.py) | Generazione degli split fissi stratificati **80% / 10% / 10%** (`train.csv`, `val.csv`, `test.csv`) con supporto all'espansione incrementale senza data leakage. |
| [src/data/dataset.py](src/data/dataset.py) | `ColorizationDataset` PyTorch e trasformazioni RGB specifiche per **Fase 1** (`128×128`) e **Fase 2** (`256×256`), con conversione in CIE Lab normalizzato `[-1, 1]`. |
| [tests/test_data_pipeline.py](tests/test_data_pipeline.py) | Suite di unit test per verificare quote per categoria, filtri qualità/scala di grigi, split 80/10/10, espansione incrementale, `DataLoader` e griglia visiva. |

---

## 2. Dettaglio delle Componenti Implementate

### 2.1 Acquisizione Selettiva da Open Images V7 (`src/data/download_open_images.py`)
Per evitare di scaricare l'intero dataset Open Images V7, lo script interroga solo i sottoinsiemi necessari tramite `fiftyone.zoo.load_zoo_dataset("open-images-v7", ...)` utilizzando le annotazioni ufficiali (`label_types=["detections", "classifications"]`).

#### Distribuzione delle 5 Categorie Semantiche (`CATEGORY_SPECS`)
La funzione `compute_category_targets(total_images)` calcola i target esatti per ciascuna categoria secondo le proporzioni definite nella proposta:

| Categoria | Quota | Target su 5.000 img (Fase 1) | Target su 15.000 img (Fase 2) | Target su 30.000 img (Fase 2 Max) | Esempi di classi Open Images V7 usate |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `natural_landscapes` | **25%** | 1.250 | 3.750 | 7.500 | Forest, Mountain, Beach, River, Waterfall, Lake, Tree, Sea, Ocean, Desert, Volcano, Valley |
| `animals` | **20%** | 1.000 | 3.000 | 6.000 | Dog, Cat, Bird, Horse, Cattle, Sheep, Bear, Elephant, Lion, Tiger, Deer, Monkey, Fish, Duck, Eagle, Owl, Fox, Rabbit, Zebra, Giraffe |
| `people` | **20%** | 1.000 | 3.000 | 6.000 | Person, Man, Woman, Boy, Girl, Human face, Human body |
| `buildings_urban` | **20%** | 1.000 | 3.000 | 6.000 | Building, House, Skyscraper, Tower, Castle, Bridge, Street light, Traffic light, Fountain, Window |
| `everyday_objects` | **15%** | 750 | 2.250 | 4.500 | Food, Table, Chair, Sofa, Bed, Furniture, Tableware, Coffee cup, Bottle, Book, Laptop, Fruit, Cake, Bread, Pizza, Bowl |

*(Prima di lanciare la query, `_filter_valid_open_images_classes` verifica i nomi delle classi rispetto all'elenco ufficiale Open Images V7 esposto da FiftyOne, evitando errori su eventuali etichette non riconosciute.)*

#### Controlli di Qualità, Deduplicazione e Ispezione Manuale
- **Validazione file (`validate_image_file`):** verifica che l'immagine si apra correttamente in RGB e che la dimensione minima (`min(width, height)`) sia almeno `--min-size` (default `256` px, così tutte le immagini della Fase 1 restano valide a risoluzione nativa anche per la Fase 2 a `256×256`).
- **Scarto immagini in scala di grigi (`is_color_image_array`):** converte una miniatura in CIE Lab e calcola la norma della crominanza $\sqrt{a^2 + b^2}$; scarta le foto B&W/monocromatiche (`mean_chroma < 2.0` oppure `95° percentile < 5.0`).
- **Deduplicazione tra categorie:** mantiene un insieme globale `seen_ids` (caricando anche eventuali voci già presenti in `data/raw/catalog.csv`) così ogni immagine appartiene a una sola macro-categoria primaria.
- **Catalogo master (`data/raw/catalog.csv`):** salva i metadati con colonne `image_id, filepath, category, width, height, phase`.
- **Ispezione visiva (`export_inspection_grid`):** genera automaticamente una griglia PNG (`outputs/inspection_samples.png`) con campioni casuali per ciascuna delle 5 categorie, utile per l'ispezione manuale prevista dalla proposta.

---

### 2.2 Split Fissi Stratificati 80% / 10% / 10% (`src/data/prepare_splits.py`)
Lo script legge `data/raw/catalog.csv` e crea tre manifest fissi in `data/splits/`:
- `data/splits/train.csv` (**80%** — `4.000` immagini su 5.000)
- `data/splits/val.csv` (**10%** — `500` immagini su 5.000)
- `data/splits/test.csv` (**10%** — `500` immagini su 5.000)

#### Caratteristiche principali
- **Stratificazione per categoria (`create_stratified_splits`):** applica le proporzioni 80/10/10 separatamente all'interno di ciascuna delle 5 categorie, mantenendo invariata la distribuzione semantica in train, val e test.
- **Espansione incrementale senza data leakage:** se `train.csv`, `val.csv` e `test.csv` esistono già (ad esempio passando dalle 5.000 immagini della Fase 1 alle 15.000–30.000 della Fase 2), tutte le immagini già assegnate restano nel proprio split originale; solo le nuove immagini vengono distribuite per raggiungere il nuovo target 80/10/10.
- **Verifica integrità (`validate_splits_integrity`):** controlla esplicitamente che nessun `image_id` compaia in più di uno split.
- **Report riassuntivo (`format_split_summary`):** stampa a schermo la tabella dei conteggi per categoria e per split.

---

### 2.3 Dataset PyTorch e Data Augmentation (`src/data/dataset.py`)
La classe `ColorizationDataset` carica i campioni dai manifest CSV (`train.csv`, `val.csv` o `test.csv`), applica le trasformazioni spaziali in RGB e restituisce i tensori CIE Lab normalizzati tramite [src/data/color_utils.py](src/data/color_utils.py).

#### Trasformazioni implementate (`build_rgb_transform`)
- **Fase 1 (`phase=1`, risoluzione `128 × 128`):**
  - `train`: `RandomResizedCrop(size=128, scale=(0.85, 1.0), interpolation=BICUBIC)` + `RandomHorizontalFlip(p=0.5)`
  - `val` / `test`: `Resize(size=128, interpolation=BICUBIC)` + `CenterCrop(size=128)` (deterministico)
- **Fase 2 (`phase=2`, risoluzione `256 × 256`):**
  - `train`: `RandomResizedCrop(size=256, scale=(0.90, 1.0), interpolation=BICUBIC)` + `RandomHorizontalFlip(p=0.5)`
  - `val` / `test`: `Resize(size=256, interpolation=BICUBIC)` + `CenterCrop(size=256)` (deterministico)

#### Output di `__getitem__`
Ogni campione restituito è un dizionario:
- `"l"`: `torch.FloatTensor` di shape `(1, H, W)` con valori in `[-1, 1]`
- `"ab"`: `torch.FloatTensor` di shape `(2, H, W)` con valori in `[-1, 1]`
- `"category"`: stringa con il nome della categoria semantica (utile in Fase 5/Step 7 per le metriche per categoria)
- `"image_id"`: identificativo univoco dell'immagine

---

## 3. Verifiche e Test Eseguiti

Sono stati creati **7 nuovi unit test** in [tests/test_data_pipeline.py](tests/test_data_pipeline.py) che coprono:
1. `test_category_targets_match_proposal_ratios`: verifica i conteggi esatti su 5.000 immagini (`1250 / 1000 / 1000 / 1000 / 750`).
2. `test_grayscale_and_resolution_validation`: verifica lo scarto di immagini in scala di grigi o sotto soglia minima di risoluzione.
3. `test_phase1_stratified_splits_exact_counts`: verifica `4.000 / 500 / 500` totali e la stratificazione esatta su ogni categoria.
4. `test_incremental_expansion_preserves_existing_splits_no_leakage`: simula l'espansione da `5.000` a `15.000` immagini controllando che tutti gli ID di Fase 1 restino negli stessi split senza sovrapposizioni.
5. `test_colorization_dataset_shapes_and_ranges[1-128]` e `[2-256]`: verifica `DataLoader`, shape `(B, 1, H, W)` e `(B, 2, H, W)`, range `[-1, 1]` e determinismo su `val`.
6. `test_export_inspection_grid`: verifica la generazione del file PNG di ispezione visiva.

Eseguendo `python -m pytest -v`, tutta la suite (Step 1 + Step 2) è passata con **18/18 test superati** (`11` di `test_color_utils.py` + `7` di `test_data_pipeline.py`).

---

## 4. Cosa Resta da Eseguire Operativamente (Download Reale)

Il codice dello Step 2 è pronto, ma **lo scaricamento effettivo delle 5.000 immagini** richiede l'installazione dei pacchetti mancanti di [requirements.txt](requirements.txt) (`fiftyone`, ecc.) e l'esecuzione dei due comandi:

```powershell
# 1. Installazione pacchetti mancanti (se non ancora installati)
pip install -r requirements.txt

# 2. Download selettivo di 5.000 immagini bilanciate da Open Images V7 + griglia di ispezione
python -m src.data.download_open_images --total-images 5000 --phase 1 --min-size 256

# 3. Generazione degli split fissi 80% / 10% / 10% (4.000 / 500 / 500)
python -m src.data.prepare_splits
```
