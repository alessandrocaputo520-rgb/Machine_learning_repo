# Implementation Plan — Progetto 2.17: Automatic Image Colorization

> **Riferimento documento:** *Project Proposal · Machine Learning for Vision and Multimedia — Project 2.17: Automatic Image Colorization*  
> **Team:** Agnese Andriani (s361835), Alessandro Caputo (s360235), Manuel Minenna (s364090)

Questo piano traduce fedelmente ogni specifica della proposta progettuale in una roadmap modulare, riproducibile e implementabile in **PyTorch** su GPU singola (16 GB VRAM, es. NVIDIA T4 / RTX-class con mixed-precision FP16).

---

## 1. Struttura Consigliata del Repository

```text
Machine_Learning/
├── configs/
│   ├── phase1_128.yaml            # Configurazione Fase 1 (5k img, 128x128)
│   └── phase2_256.yaml            # Configurazione Fase 2 (15k-30k img, 256x256)
├── data/
│   ├── raw/                       # Immagini scaricate via FiftyOne
│   ├── splits/                    # Manifest fissi (train.csv, val.csv, test.csv) con categoria
│   └── ab_gamut_stats/            # Griglia quantizzata (step 10), prior empirici e pesi di ribilanciamento
├── src/
│   ├── data/
│   │   ├── download_open_images.py  # Script FiftyOne per download bilanciato per categoria
│   │   ├── prepare_splits.py        # Generazione split fissi stratificati (80/10/10) e sanity check
│   │   ├── color_utils.py           # Conversioni RGB <-> CIE Lab e normalizzazioni [-1, 1]
│   │   └── dataset.py               # PyTorch Dataset + Data Augmentation per Fase 1 e Fase 2
│   ├── models/
│   │   ├── unet_resnet34.py         # Encoder ResNet-34 pretrained + Bottleneck + Decoder simmetrico
│   │   └── color_quantization.py    # Discretizzazione ab (grid size 10), soft-encoding & annealed-mean
│   ├── losses/
│   │   ├── regression.py            # MSE (L2) e Smooth L1 (Huber) su canali ab
│   │   ├── classification.py        # Multinomial Cross-Entropy con class rebalancing [Zhang et al. 2016]
│   │   └── perceptual.py            # L1 chrominance + Feature Loss da VGG-16 frozen [Johnson et al. 2016]
│   ├── training/
│   │   ├── engine.py                # Loop train/val con FP16 AMP, grad accumulation, early stopping
│   │   └── schedulers.py            # CosineAnnealingLR, ReduceLROnPlateau, Cosine + 2-epoch Linear Warmup
│   └── evaluation/
│       ├── metrics.py               # PSNR, SSIM, chrominance L1/L2, statistiche di colorfulness
│       └── visualize.py             # Griglie side-by-side tra loss e analisi per categoria
├── scripts/
│   ├── train.py                     # Entry point training (Fase 1 e Fase 2 con load weights Fase 1)
│   └── evaluate.py                  # Valutazione completa su held-out test set (globale + 5 categorie)
├── checkpoints/                     # Pesi salvati (best_val_loss, last, phase1 -> phase2)
├── outputs/                         # Metriche JSON/CSV e confronti visivi qualitativi
└── requirements.txt
```

---

## 2. Setup Ambiente e Dipendenze

### Requisiti Principali
- **Python 3.10+**
- **PyTorch & Torchvision** (supporto CUDA per training FP16 su GPU da 16 GB VRAM)
- **FiftyOne** (`fiftyone`) per query, filtro annotazioni e download selettivo da **Open Images V7**
- **Elaborazione Immagini & Color Space:** `scikit-image` (conversione accurata `rgb2lab` / `lab2rgb`), `Pillow`, `opencv-python` / `albumentations` oppure `torchvision.transforms.v2`
- **Metriche & Analisi:** `torchmetrics` o `scikit-image.metrics` (PSNR, SSIM), `numpy`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `tqdm`

### Verifica Ambientale Iniziale
1. Verificare disponibilità CUDA, supporto `torch.amp.autocast('cuda', dtype=torch.float16)` e memoria VRAM (~16 GB).
2. Fissare i seed globali (`torch`, `numpy`, `random`) per garantire riproducibilità negli esperimenti comparativi.

---

## 3. Acquisizione Dataset, Categorie, Split e Spazio Colore (Sezione 2)

### 3.1 Download Selettivo da Open Images V7 con FiftyOne
Implementare `src/data/download_open_images.py` utilizzando `fiftyone.zoo.load_zoo_dataset("open-images-v7", ...)` filtrando tramite le annotazioni ufficiali (classificazioni/detection labels di Open Images V7) senza scaricare l'intera collezione, rispettando esattamente la distribuzione delle **5 categorie semantiche**:

| Categoria Semantica | Quota Target | Esempi di Classi / Label Open Images V7 | Fase 1 (5.000 img) | Fase 2 (15.000 img) | Fase 2 Max (30.000 img) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Natural landscapes** | **25%** | Forest, Mountain, Beach, River, Sky, Waterfall, Lake | 1.250 | 3.750 | 7.500 |
| **Animals** | **20%** | Dog, Cat, Bird, Wildlife, Horse, Deer, Fish | 1.000 | 3.000 | 6.000 |
| **People** | **20%** | Person, Man, Woman, Portrait, Human face, Group | 1.000 | 3.000 | 6.000 |
| **Buildings & urban environments** | **20%** | Building, Street, Cityscape, House, Bridge, Tower | 1.000 | 3.000 | 6.000 |
| **Everyday objects & scenes** | **15%** | Food, Furniture, Tableware, Chair, Book, Household | 750 | 2.250 | 4.500 |
| **Totale** | **100%** | — | **5.000** | **15.000** | **30.000** |

**Controllo qualità e ispezione manuale:**
- Scartare automaticamente immagini già in scala di grigi (bassa varianza su canali `a, b` o canali `R == G == B`), immagini corrotte o troppo piccole (`min(H, W) < 256` se destinate anche alla Fase 2).
- Evitare duplicati tra categorie assegnando ogni immagine a una sola macro-categoria primaria e ispezionando manualmente un campione casuale per ciascuna delle 5 categorie (come previsto dalla proposta) per verificare la coerenza semantica e il mantenimento delle proporzioni.

### 3.2 Partizionamento Fisso (80% / 10% / 10%)
Implementare `src/data/prepare_splits.py` con split stratificato per categoria:
- **Fase 1 (5.000 immagini):** `4.000` Train / `500` Validation / `500` Test.
- **Fase 2 (espansione progressiva 10.000–15.000 fino a 30.000 immagini):** `80%` Train / `10%` Validation / `10%` Test.
- **Vincolo di consistenza:** salvare gli split in manifest fissi (`train.csv`, `val.csv`, `test.csv`) riutilizzati identici in tutti gli esperimenti (Regressione $L_2$, Smooth $L_1$, Classificazione Quantizzata, Perceptual Loss). Quando si espande il dataset dalla Fase 1 alla Fase 2, mantenere le assegnazioni originali (nessun campione `val`/`test` della Fase 1 deve finire nel `train` della Fase 2).

### 3.3 Conversione CIE Lab e Normalizzazione
Implementare `src/data/color_utils.py`:
- **RGB → CIE Lab:** convertire l'immagine RGB (`float32` in `[0, 1]`) in spazio CIE Lab (`L ∈ [0, 100]`, `a, b ∈ [-128, 127]`).
- **Normalizzazione Input:**
  $$L_{\text{norm}} = \frac{L}{50.0} - 1.0 \quad \in [-1, 1]$$
- **Normalizzazione Target:**
  $$a_{\text{norm}} = \frac{a}{128.0}, \quad b_{\text{norm}} = \frac{b}{128.0} \quad (\text{clamped in } [-1, 1])$$
  *(Nota: verificare che l'unnormalizzazione inversa moltiplichi esattamente per i rispettivi fattori prima di `lab2rgb`, con clipping sicuro sul gamut RGB `[0, 1]`.)*

### 3.4 Data Augmentation (Differenziata per Fase)
Applicata in spazio RGB **prima** della conversione a CIE Lab (in `src/data/dataset.py`):
- **Fase 1 (`128 × 128`):**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomResizedCrop(size=128, scale=(0.85, 1.0))`
- **Fase 2 (`256 × 256`):**
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomResizedCrop(size=256, scale=(0.9, 1.0))`
- **Validation / Test:** Resize deterministico + CenterCrop alla risoluzione target (`128×128` o `256×256`), senza flip/crop casuali.

---

## 4. Architettura della Rete: U-Net con Encoder ResNet-34 Pretrained (Sezione 3.1)

Implementare in `src/models/unet_resnet34.py` seguendo fedelmente dimensioni dei tensori, blocchi e skip connections specificati nella Sezione 3.1 (mostrati sotto per input $256 \times 256$; per $128 \times 128$ tutte le dimensioni spaziali scalano proporzionalmente di $1/2$).

### 4.1 Input Adaptation & Stem (Stage 0)
- **Input:** tensore singolo canale $L_{\text{norm}}$ di forma `(B, 1, H, W)` con $H = W \in \{128, 256\}$.
- **Adattamento a 3 canali:** `Conv2d(1, 3, kernel_size=1)` apprendibile (opzione primaria indicata nella proposta; alternativa configurabile: replicazione su 3 canali `x.repeat(1, 3, 1, 1)` per sfruttare direttamente i filtri `conv1` RGB pretrained di ResNet-34).
- **Stem ResNet-34 pretrained (`torchvision.models.resnet34`):** `Conv 7×7 (stride=2, padding=3)` → `BatchNorm2d` → `ReLU`.
- **Output Stem (`Skip 1`):** `64 × 128 × 128` (per input `256 × 256`; `64 × 64 × 64` per `128 × 128`).

### 4.2 Multi-Scale ResNet-34 Encoder (Stages 1–4)
Estrarre le feature intermedie dai 4 stage residui del backbone pretrained:
1. **Stage 1:** `MaxPool 3×3 (stride=2, padding=1)` + `3 × BasicBlock` (`layer1`) → output `64 × 64 × 64` (**Skip 2**).
2. **Stage 2:** `4 × BasicBlock` con `stride=2` (`layer2`) → output `128 × 32 × 32` (**Skip 3**).
3. **Stage 3:** `6 × BasicBlock` con `stride=2` (`layer3`) → output `256 × 16 × 16` (**Skip 4**).
4. **Stage 4:** `3 × BasicBlock` con `stride=2` (`layer4`) → output `512 × 8 × 8` ($H/32$; `512 × 4 × 4` per `128 × 128`).

### 4.3 Bottleneck
- Alla risoluzione $H/32$ (`8 × 8` per `256×256`; `4 × 4` per `128×128`), processare la mappa a `512` canali attraverso **due layer convoluzionali consecutivi**:
  - `Conv2d(512, 512, kernel_size=3, padding=1)` → `BatchNorm2d(512)` → `LeakyReLU(negative_slope=0.2)`
  - `Conv2d(512, 512, kernel_size=3, padding=1)` → `BatchNorm2d(512)` → `LeakyReLU(negative_slope=0.2)`

### 4.4 Symmetric Decoder & Skip Connections
Cinque blocchi simmetrici di decoding con upsampling $\times 2$ (supportando via config `Upsample(scale_factor=2, mode='bilinear', align_corners=False)` oppure `ConvTranspose2d` con stride 2) e concatenazione diretta (`torch.cat`) con le skip connections corrispondenti:

1. **Decoder Block 1:** Upsample $\times 2$ (`512 × 16 × 16`) + `torch.cat` con `Skip 4` (`256 × 16 × 16`) → `768` ch → `2 × (Conv 3×3, BatchNorm, ReLU)` → **`256 × 16 × 16`**.
2. **Decoder Block 2:** Upsample $\times 2$ (`256 × 32 × 32`) + `torch.cat` con `Skip 3` (`128 × 32 × 32`) → `384` ch → `2 × (Conv 3×3, BatchNorm, ReLU)` → **`128 × 32 × 32`**.
3. **Decoder Block 3:** Upsample $\times 2$ (`128 × 64 × 64`) + `torch.cat` con `Skip 2` (`64 × 64 × 64`) → `192` ch → `2 × (Conv 3×3, BatchNorm, ReLU)` → **`64 × 64 × 64`**.
4. **Decoder Block 4:** Upsample $\times 2$ (`64 × 128 × 128`) + `torch.cat` con `Skip 1` (`64 × 128 × 128`) → `128` ch → `2 × (Conv 3×3, BatchNorm, ReLU)` → **`64 × 128 × 128`**.
5. **Decoder Block 5 & Output Head:**
   - Upsample $\times 2$ → **`256 × 256`** (`128 × 128` in Fase 1) tramite `Conv 3×3` + `ReLU` (riduzione es. `64 → 32` o `64 → 64`).
   - **Head Regressione / Perceptual:** `Conv2d(..., 2, kernel_size=1)` + **`Tanh()`** → output $(\hat{a}, \hat{b}) \in [-1, 1]$.
   - **Head Classificazione Quantizzata (variante Sez. 3.2):** `Conv2d(..., Q, kernel_size=1)` (senza `Tanh`, logits su $Q$ bin colore) così da condividere integralmente encoder, bottleneck e decoder tra tutti gli obiettivi di apprendimento.

---

## 5. Obiettivi di Apprendimento (Sezione 3.2)

Implementare un modulo modulare selezionabile da file YAML in modo da confrontare rigorosamente tutte le loss sullo stesso backbone e sugli stessi split:

### 5.1 Baseline: Pixel-wise Regression Losses
1. **Mean Squared Error ($L_2$)** nello spazio $ab$ normalizzato:
   $$\mathcal{L}_{L_2} = \frac{1}{2HW} \sum_{h,w} \left\| (\hat{a}, \hat{b})_{h,w} - (a, b)_{h,w} \right\|_2^2$$
2. **Smooth $L_1$ (Huber) Loss** nello spazio $ab$ normalizzato (`nn.SmoothL1Loss`).
*Scopo:* stabilire il baseline quantitativo di fedeltà pixel-wise e documentare il fenomeno di desaturazione ("sepia-toned" / medie multimodali) previsto dalla letteratura [6].

### 5.2 Quantized Color Classification with Class Rebalancing [Zhang et al., ECCV 2016]
Implementare in `src/models/color_quantization.py` e `src/losses/classification.py`:
1. **Discretizzazione Gamut $ab$ (Grid size = 10):**
   - Costruire la griglia dei bin in-gamut nello spazio $(a, b)$ con passo `10` (es. centri griglia da `-110` a `+110` con step `10` filtrando i bin effettivamente raggiungibili nello spazio sRGB, ottenendo i classici $Q \approx 313$ bin in-gamut).
2. **Soft-encoding dei target:**
   - Per ogni pixel $(a, b)$ di ground truth, trovare i 5 nearest-neighbor bin nella griglia e pesare con kernel gaussiano ($\sigma = 5$) per ottenere la distribuzione target $Z \in [0, 1]^{Q \times H \times W}$.
3. **Class Rebalancing (Inverse Class Rarity):**
   - Calcolare la distribuzione empirica $\tilde{p}$ dei bin quantizzati sul **training set** (senza usare val/test!).
   - Applicare smoothing con distribuzione uniforme ($\lambda = 0.5$) e calcolare i pesi per classe $w_q \propto ((1-\lambda)\tilde{p}_q + \lambda / Q)^{-1}$ normalizzati a media unitaria.
   - Ottimizzare la **Multinomial Cross-Entropy pesata** per pixel.
4. **Annealed-Mean Decoding (Inferenza):**
   - Applicare softmax ai logits predetti $\hat{Z}$ con temperatura $T$ (es. $T = 0.38$ come in [6]):
     $$p_q(T) = \frac{\exp(\log \hat{z}_q / T)}{\sum_{j} \exp(\log \hat{z}_j / T)}$$
   - Ricostruire i valori continui $(\hat{a}, \hat{b})$ come media attesa sui centri dei bin $\sum_q p_q(T) \cdot c_q$.

### 5.3 Perceptual / Feature Loss [Johnson et al., ECCV 2016]
Implementare in `src/losses/perceptual.py`:
- **Componente chrominance:** $\mathcal{L}_{L_1}$ diretto tra $(\hat{a}, \hat{b})$ e $(a, b)$ ground truth.
- **Componente perceptual VGG-16:**
  - Ricomporre in modo differenziabile l'immagine RGB predetta $\hat{I}_{\text{RGB}}$ da $(L, \hat{a}, \hat{b})$ (implementando `lab_to_rgb` in PyTorch differenziabile, oppure mantenendo i gradienti attraverso la trasformazione inversa da Lab a sRGB).
  - Estrarre le feature map da una **VGG-16 pretrained congelata (`requires_grad=False`)** su layer di alto/medio livello (es. `relu2_2`, `relu3_3`, `relu4_3`, normalizzando gli input RGB con media/std ImageNet).
  - Calcolare $\mathcal{L}_{\text{feat}} = \sum_l w_l \|\phi_l(\hat{I}_{\text{RGB}}) - \phi_l(I_{\text{RGB}})\|_1$ (o $L_2$).
- **Loss totale:**
  $$\mathcal{L}_{\text{total}} = \lambda_{L_1} \mathcal{L}_{L_1}^{(ab)} + \lambda_{\text{perc}} \mathcal{L}_{\text{feat}}^{\text{VGG-16}}$$
  *(Bilanciando $\lambda_{L_1}$ e $\lambda_{\text{perc}}$ su validation set nella Fase 1).*

---

## 6. Configurazione e Strategia di Training Progressivo (Sezione 4)

Tutti i parametri sotto riportati rispecchiano **letteralmente** la tabella della Sezione 4 della proposta:

| Parametro / Impostazione | Fase 1: Prototype & Baseline | Fase 2: High-Resolution Scaling |
| :--- | :--- | :--- |
| **Risoluzione Input / Target** | `128 × 128 px` | `256 × 256 px` (**inizializzata dai pesi Fase 1**) |
| **Dataset Size (Train / Val / Test)** | `5.000` immagini (`4.000 / 500 / 500`) | `15.000–30.000` immagini (`80% / 10% / 10%`) |
| **Precisione & Hardware** | FP16 Mixed Precision (`torch.amp`), Single GPU (16 GB VRAM) | FP16 Mixed Precision (`torch.amp`), Single GPU (16 GB VRAM) |
| **Optimizer & Momentum** | `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=1e-4`) | `AdamW` ($\beta_1=0.9, \beta_2=0.999$, `weight_decay=1e-4`) |
| **Learning Rate Iniziale** | `2e-4` (decoder / bottleneck / adapter), `5e-5` (encoder pretrained) | `1e-4` (decoder), `2e-5` (encoder) |
| **LR Scheduler** | `CosineAnnealingLR` (`eta_min=1e-6`) **oppure** `ReduceLROnPlateau` | `CosineAnnealingLR` con **2-epoch linear warmup** |
| **Batch Size** | `32` | `16` con **gradient accumulation ×2** → **effective batch size 32** |
| **Epoche & Early Stopping** | `30–40` epoche (`patience = 6` su val loss) | `20–30` epoche (`patience = 5` su val loss) |
| **Data Augmentation** | `RandomHorizontalFlip(p=0.5)`, `RandomResizedCrop(scale=(0.85, 1.0))` | `RandomHorizontalFlip(p=0.5)`, `RandomResizedCrop(scale=(0.9, 1.0))` |
| **Tempo Stimato (T4 GPU)** | `~1.5–2 ore` | `~5–8 ore` (per 15k–30k immagini) |

### Dettagli Operativi di Implementazione del Training
1. **Parametri Differenziati nell'Optimizer:** separare i `param_groups` in `AdamW` tra `encoder` (ResNet-34 stem + layer1-4) e `decoder` (input adapter `1×1`, bottleneck, decoder blocks 1–5 e output head).
2. **Trasferimento Pesi Fase 1 → Fase 2:** la rete è fully-convolutional (`H/32` bottleneck + upsampling relativo), quindi i checkpoint salvati a `128×128` si caricano direttamente per il fine-tuning a `256×256` senza alcuna modifica ai layer.
3. **Stabilità FP16:** usare `torch.amp.GradScaler('cuda')`; nella `Perceptual Loss` e nella `Class-Rebalanced Cross-Entropy`, eseguire il calcolo della loss (es. `log_softmax`, `lab_to_rgb`) in `float32` per evitare underflow/NaN.
4. **Ordine Esecuzione Esperimenti:**
   - **Step A (Fase 1 - 128×128, 5k img):** addestrare e confrontare le configurazioni di loss ($L_2$, Smooth $L_1$, Quantized Classification, $L_1$ + VGG-16 Perceptual) e verificare lo scheduler migliore (`CosineAnnealingLR` vs `ReduceLROnPlateau`).
   - **Step B (Fase 2 - 256×256, 15k–30k img):** inizializzare dai pesi migliori di Fase 1 per ciascuna famiglia di loss, espandere il dataset a 10k–15k (fino a 30k se le risorse lo consentono) ed eseguire il fine-tuning ad alta risoluzione.

---

## 7. Valutazione Quantitativa e Qualitativa (Sezione 5)

Implementare `src/evaluation/metrics.py`, `src/evaluation/visualize.py` e `scripts/evaluate.py` da eseguire **esclusivamente sull'held-out test set** (globale + disaggregato su tutte e **5 le categorie semantiche**):

### 7.1 Valutazione Quantitativa
1. **PSNR (Peak Signal-to-Noise Ratio):** tra immagine RGB ricostruita e immagine RGB ground truth.
2. **SSIM (Structural Similarity Index Measure) [Wang et al., 2004]:** tra immagine RGB ricostruita e RGB ground truth, per verificare che la maggiore vividezza dei colori non comprometta la fedeltà strutturale.
3. **Chrominance-specific $L_1$ e $L_2$ error:** errore medio nei canali $(a, b)$ rispetto al ground truth.
4. **Colorfulness Statistics:** calcolo della metrica di colorfulness (es. indice di Hasler & Süsstrunk su RGB e distribuzione della norma chroma $\sqrt{a^2 + b^2}$) confrontata con la distribuzione del ground truth per quantificare l'assenza di desaturazione.
5. **Tabella Comparativa Finale:** report automatico Markdown/CSV che confronta tutti i modelli ($L_2$, Smooth $L_1$, Quantized Classification, $L_1$ + Perceptual VGG-16) sia complessivamente sia per ciascuna delle 5 categorie (*Natural landscapes*, *Animals*, *People*, *Buildings & urban environments*, *Everyday objects & scenes*).

### 7.2 Valutazione Qualitativa
Generazione automatica di pannelli visivi **side-by-side** (Input Grayscale $L$ | Regression $L_2$ | Smooth $L_1$ | Quantized Classification | Perceptual VGG-16 | Ground Truth RGB) campionati da tutte e 5 le categorie, focalizzandosi su:
- **Realismo cromatico** (coerenza semantica di pelle, cielo, vegetazione, edifici).
- **Consistenza dei bordi** (assenza di *color bleeding* lungo i contorni degli oggetti).
- **Saturazione su scene ambigue** (oggetti quotidiani, abbigliamento, veicoli) per evidenziare il trade-off tra fedeltà pixel-wise e vividezza percettiva.

---

## 8. Roadmap Operativa Step-by-Step

1. **Setup progetto & Color Utils:** creare struttura directory, `requirements.txt`, `color_utils.py` e unit test rapidi di round-trip `RGB -> Lab -> norm -> unnorm -> RGB`.
2. **Data Pipeline (FiftyOne + Split):** scaricare il dataset iniziale da `5.000` immagini bilanciato secondo le 5 quote (25/20/20/20/15%), ispezionare un campione per categoria e generare `train/val/test` fissi (4.000/500/500).
3. **Architettura U-Net ResNet-34:** implementare encoder, bottleneck, decoder + test unitario delle shape su batch sintetici `(B, 1, 128, 128)` e `(B, 1, 256, 256)`.
4. **Losses & Quantization:** implementare `L2`, `Smooth L1`, `Quantized Color Classification` (griglia 10 + prior training set + annealed-mean) e `L1 + VGG-16 Perceptual`.
5. **Training Engine & Fase 1 (128×128):** implementare `engine.py` con FP16 AMP, scheduler, early stopping (`patience=6`) ed eseguire i 4 run di Fase 1 su 5.000 immagini.
6. **Scaling Dataset & Fase 2 (256×256):** espandere il dataset con FiftyOne a `15.000` (fino a `30.000`) immagini mantenendo gli split fissi 80/10/10 senza data leakage, quindi eseguire fine-tuning da pesi Fase 1 con grad accumulation $\times 2$, warmup di 2 epoche ed early stopping (`patience=5`).
7. **Valutazione Finale & Analisi Empirica:** calcolare PSNR, SSIM, $L_1/L_2$ cromatico e statistiche di colorfulness su tutto il test set e per singola categoria, esportare le griglie side-by-side e sintetizzare i risultati del trade-off fedeltà vs. vividezza.
