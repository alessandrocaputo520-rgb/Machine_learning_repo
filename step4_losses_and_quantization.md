# Step 4 — Losses & Quantization

Questo documento riassume tutto ciò che è stato implementato e verificato nello **Step 4** di [implementation_plan.md](implementation_plan.md), in aderenza alla Sezione 3.2 e alla Sezione 4 della proposta di progetto (*Project 2.17 – Automatic Image Colorization*). Lo step fornisce le **quattro funzioni obiettivo** da confrontare sullo stesso backbone `UNetResNet34` e sugli stessi split:

1. Regressione **MSE ($L_2$)**
2. Regressione **Smooth $L_1$ (Huber)**
3. **Classificazione quantizzata** con class rebalancing [Zhang et al., 2016]
4. **$L_1$ + VGG-16 Perceptual Loss** [Johnson et al., 2016]

---

## 1. Panoramica dei File Creati / Aggiornati

| File | Ruolo |
| :--- | :--- |
| [src/models/color_quantization.py](src/models/color_quantization.py) | `ColorQuantizer`: griglia ab in-gamut (step 10), soft-encoding a 5 vicini (σ = 5), annealed-mean decoding; funzioni per prior empirico e pesi di ribilanciamento; salvataggio/caricamento statistiche; CLI per calcolarle sul train set. |
| [src/losses/regression.py](src/losses/regression.py) | `L2Loss` e `SmoothL1Loss` sui canali ab normalizzati. |
| [src/losses/classification.py](src/losses/classification.py) | `ClassRebalancedCrossEntropyLoss`: cross-entropy multinomiale con target soft e pesi per rarità di classe. |
| [src/losses/perceptual.py](src/losses/perceptual.py) | `VGG16FeatureExtractor` (congelata) e `PerceptualLoss` ($L_1$ crominanza + feature loss VGG-16). |
| [src/losses/\_\_init\_\_.py](src/losses/__init__.py) | Factory `build_loss(name, ...)` e `head_type_for_loss(name)`. |
| [src/models/\_\_init\_\_.py](src/models/__init__.py) | Esporta anche `ColorQuantizer` e le utility di prior/pesi. |
| [tests/test_color_quantization.py](tests/test_color_quantization.py) | 12 unit test su gamut, soft-encoding, annealed-mean, pesi e statistiche. |
| [tests/test_losses.py](tests/test_losses.py) | 18 unit test sulle loss, sulla factory e sull'integrazione con la U-Net. |

### Interfaccia comune delle loss

Tutte le loss sono `nn.Module` con la stessa firma, così il training engine (Step 5) può usarle in modo uniforme:

```python
loss = loss_fn(prediction, target_ab, l_norm)   # -> scalare float32
```

| Loss (`name` nella factory) | `head_type` richiesto dalla `UNetResNet34` | `prediction` | Usa `l_norm`? |
| :--- | :--- | :--- | :---: |
| `l2` | `regression` | `(B, 2, H, W)` in `[-1, 1]` | no |
| `smooth_l1` | `regression` | `(B, 2, H, W)` in `[-1, 1]` | no |
| `classification` | `classification` | logits `(B, Q, H, W)` | no |
| `perceptual` | `regression` | `(B, 2, H, W)` in `[-1, 1]` | **sì** |

Esempio d'uso:

```python
from src.losses import build_loss, head_type_for_loss
from src.models import ColorQuantizer, UNetResNet34

quantizer = ColorQuantizer()
model = UNetResNet34(head_type=head_type_for_loss("classification"),
                     num_classes=quantizer.num_bins)
loss_fn = build_loss("classification", quantizer=quantizer, class_weights=weights)
loss = loss_fn(model(l_norm), ab_target, l_norm)
```

---

## 2. Regressione Pixel-wise (`src/losses/regression.py`)

Entrambe le loss lavorano nello spazio $ab$ **normalizzato** (`[-1, 1]`, cioè Lab/128), lo stesso della head `Tanh` della rete.

- **`L2Loss`** — implementa
  $$\mathcal{L}_{L_2} = \frac{1}{2HW} \sum_{h,w} \left\| (\hat a, \hat b)_{h,w} - (a, b)_{h,w} \right\|_2^2$$
  mediato sul batch, cioè `F.mse_loss` (media su `B, 2, H, W`). Il test verifica l'uguaglianza con la formula esplicita.
- **`SmoothL1Loss(beta=0.1)`** — wrapper di `F.smooth_l1_loss`.
  > **Scelta di design:** il default di PyTorch è `beta = 1`, ma con ab normalizzato in `[-1, 1]` gli errori tipici sono ben sotto 1, quindi la loss resterebbe sempre nel tratto quadratico (cioè quasi un $L_2$ scalato di 0.5) e il confronto $L_2$ vs Smooth $L_1$ perderebbe senso. Con `beta = 0.1` (≈ 12.8 unità Lab) il tratto lineare entra in gioco sugli errori grandi. È un parametro configurabile (`build_loss("smooth_l1", beta=...)`).

Entrambe convertono gli input in `float32` e validano le shape (`ValueError` se non sono `(B, 2, H, W)` identiche).

---

## 3. Quantizzazione dello Spazio ab (`src/models/color_quantization.py`)

### 3.1 Griglia in-gamut (`build_in_gamut_bins`)
- Il piano $(a, b)$ è diviso in celle quadrate di lato `grid_size = 10`, con centri multipli di 10 in `[-110, 110]`.
- Un bin è **in-gamut** se contiene almeno un colore sRGB valido: lo script enumera l'intero cubo RGB a 8 bit (`256³` colori, a piani di rosso), li converte in Lab con `rgb_to_lab_np` e marca le celle occupate.
- Il risultato è memorizzato in cache (`lru_cache`), perché il calcolo richiede qualche secondo.

> **Nota su Q:** con questa definizione si ottengono **Q = 261 bin** (`a ∈ [-90, 100]`, `b ∈ [-110, 90]`), non i 313 del paper originale. Il numero esatto del paper dipende dalla procedura con cui gli autori hanno definito il gamut (non riproducibile dalla sola descrizione); la nostra definizione ha però la proprietà utile che **ogni pixel di un'immagine reale ricade in un bin esistente**. `Q` non è hardcoded: si legge da `quantizer.num_bins` ed è questo valore da passare a `UNetResNet34(num_classes=...)` (il default `313` della rete è solo un placeholder).

### 3.2 Soft-encoding a 5 vicini (σ = 5)
Per ogni pixel ground-truth $(a, b)$, i 5 bin più vicini ricevono un peso gaussiano

$$w_k \propto \exp\!\left(-\frac{d_k^2}{2\sigma^2}\right), \qquad \sigma = 5, \quad \sum_{k=1}^{5} w_k = 1 .$$

Scelte implementative:
- **Lookup table (LUT).** Un tensore denso $Z \in \mathbb{R}^{B \times Q \times H \times W}$ con `B=32`, `256×256` pesa ≈ 2 GB. Per questo la ricerca dei vicini è **precalcolata una volta** su tutti i valori interi di $(a, b) \in [-128, 127]^2$ (65.536 punti) e a runtime è un semplice indexing (arrotondando ab all'intero più vicino: errore ≤ 0.5 unità Lab, trascurabile rispetto a σ = 5). Il test confronta la LUT con la ricerca esatta (`knn_soft_weights`) sui punti interi: identiche.
- **Rappresentazione sparsa.** `soft_encode_sparse(ab)` restituisce `(indices, weights)` di shape `(B, 5, H, W)`; la loss usa solo questi. `soft_encode(ab)` costruisce la versione densa `(B, Q, H, W)` (utile in test e visualizzazione).
- **Stabilità numerica.** I pesi sono calcolati sottraendo la distanza minima al quadrato (matematicamente identico dopo la normalizzazione): senza questo accorgimento, per colori molto fuori gamut tutti gli `exp` andavano in underflow a 0 e la normalizzazione produceva `NaN` (bug trovato e corretto durante i test).
- `quantize_hard(ab)` restituisce il bin più vicino per pixel `(B, H, W)`.

### 3.3 Annealed-mean decoding (`decode_annealed_mean`)
Dati i logits $\hat Z$:

$$p_q(T) = \frac{\exp(\log \hat z_q / T)}{\sum_j \exp(\log \hat z_j / T)}, \qquad (\hat a, \hat b) = \sum_q p_q(T)\, c_q$$

con $c_q$ i centri dei bin e $T = 0.38$ di default. Poiché $\log \hat z$ corrisponde a `log_softmax(logits)`, la formula è equivalente a `softmax(logits / T)`. L'output è già in scala normalizzata `[-1, 1]`, pronto per `recombine_lab_to_rgb_*`. Il test verifica i casi limite: $T \to 0$ ⇒ moda, $T = 1$ ⇒ media pura, e che una $T$ bassa produce crominanza media maggiore (colori più vividi).

### 3.4 Class rebalancing (prior sul solo training set)
1. `accumulate_bin_counts(quantizer, batches)` conta i pixel per bin (assegnazione hard al bin più vicino) iterando i batch di ab.
2. `compute_empirical_prior(counts)` → distribuzione $\tilde p$.
3. `compute_class_weights(prior, lambda_mix=0.5)`:
   $$w_q \propto \left((1-\lambda)\,\tilde p_q + \frac{\lambda}{Q}\right)^{-1}$$
   normalizzati in modo che $\sum_q \tilde p_q w_q = 1$ (**il peso medio per pixel vale 1**, come nel paper originale: la scala della loss resta confrontabile con quella non pesata).
4. `save_ab_stats` / `load_ab_stats` / `build_quantizer_from_stats` salvano e rileggono in `data/ab_gamut_stats/`: `ab_bins.npy`, `bin_counts.npy`, `prior.npy`, `class_weights.npy`.

**CLI per calcolare i pesi** (usa i soli campioni di `train.csv`, con trasformazione deterministica senza crop/flip casuali, così nessun dato di val/test entra nelle statistiche):

```powershell
.venv\Scripts\python.exe -m src.models.color_quantization --manifest data/splits/train.csv --phase 1 --output-dir data/ab_gamut_stats
```

---

## 4. Cross-Entropy con Class Rebalancing (`src/losses/classification.py`)

$$\mathcal{L}_{cl} = -\frac{1}{BHW}\sum_{b,h,w} v(Z_{b,h,w}) \sum_{q} Z_{b,h,w,q}\,\log \hat Z_{b,h,w,q}, \qquad v(Z_{h,w}) = w_{q^{\star}},\; q^{\star} = \operatorname{arg\,max}_q Z_{h,w,q}$$

- `log_softmax` e tutto il calcolo sono forzati in **`float32`** con `autocast` disabilitato (stabilità sotto FP16).
- La loss **non costruisce mai** il tensore denso $Z$: usa `log_probs.gather(1, indices)` sui soli 5 bin non nulli, mantenendo la memoria a $O(B \cdot K \cdot H \cdot W)$.
- Se `class_weights=None` la loss è la cross-entropy soft non pesata (utile come ablation).
- I test confrontano il risultato con un'implementazione densa di riferimento (con e senza pesi), verificano che il minimo coincida con l'entropia di $Z$, che un peso 5 su un bin moltiplichi la loss per 5, e che funzioni con logits `bfloat16`.

---

## 5. Perceptual Loss $L_1$ + VGG-16 (`src/losses/perceptual.py`)

$$\mathcal{L}_{total} = \lambda_{L_1}\,\|\hat{ab} - ab\|_1 + \lambda_{perc} \sum_{l \in \mathcal{S}} w_l\, \left\|\phi_l(\hat I_{RGB}) - \phi_l(I_{RGB})\right\|_1$$

dove $\mathcal{S}$ è l'insieme dei layer VGG-16 usati (default: `relu2_2`, `relu3_3`, `relu4_3`) e $\phi_l$ le relative attivazioni.

- **Ricostruzione RGB differenziabile:** $\hat I_{RGB}$ si ottiene da $(L, \hat a, \hat b)$ con `recombine_lab_to_rgb_torch` (Step 1), quindi il gradiente raggiunge la rete. L'immagine ground-truth è calcolata in `torch.no_grad()`.
- **`VGG16FeatureExtractor`:** `torchvision.models.vgg16` con pesi ImageNet (`IMAGENET1K_V1`), troncata all'ultimo layer richiesto, `requires_grad=False` e **sempre in `eval()`** (il metodo `train()` è sovrascritto per non riattivare mai dropout/BN). Gli input sono normalizzati con media/std ImageNet. Layer disponibili: `relu1_2`, `relu2_2`, `relu3_3`, `relu4_3`, `relu5_3`.
- **Parametri:** `lambda_l1=1.0`, `lambda_perc=0.1` (valori di partenza da **bilanciare sul validation set in Fase 1**), `layer_weights`, `feature_norm` (`"l1"` default o `"l2"`), `pretrained`.
- `forward_components(...)` restituisce `{"l1", "perceptual", "total"}` per poter loggare separatamente i due termini durante il training.
- Tutto il calcolo è in `float32` (autocast disabilitato). `l_norm` è obbligatorio (`ValueError` se mancante o di shape errata).
- Al primo utilizzo con `pretrained=True`, PyTorch scarica automaticamente i pesi VGG-16 (~528 MB) nella cache `torch.hub`.

---

## 6. Verifiche e Test Eseguiti

Eseguendo `$env:MPLBACKEND="Agg"; .venv\Scripts\python.exe -m pytest -q`, tutta la suite è passata: **59/59 test** (`29` degli Step 1–3 + `12` di `test_color_quantization.py` + `18` di `test_losses.py`).

Copertura principale dei nuovi test:
- **Gamut:** bin su griglia multipla di 10, nessun duplicato, grigio neutro $(0, 0)$ presente, angolo saturo $(-110, 110)$ assente.
- **Soft-encoding:** pesi ≥ 0 e somma 1, vicini ordinati per distanza, LUT identica alla ricerca esatta, versione densa coerente con la sparsa, centro del bin → stesso bin e peso massimo, valore atteso ≈ colore originale (±5 unità Lab).
- **Annealed-mean:** limiti $T \to 0$ / $T = 1$, range `[-1, 1]`, ricostruzione di un colore soft-encoded, errori su input non validi.
- **Pesi di rebalancing:** formula, normalizzazione, monotonia (classe più rara ⇒ peso maggiore), effetto di $\lambda$, roundtrip su disco.
- **Loss:** uguaglianza con le formule di riferimento, gradienti finiti, VGG congelata (nessun gradiente sui suoi parametri) e sempre in `eval`, validazione degli input.
- **Integrazione:** forward + backward di `UNetResNet34` con ciascuna delle 4 loss (head `regression` per $L_2$/Smooth $L_1$/Perceptual, head `classification` con `num_classes = Q` + annealed-mean in output).

*(Nota: i test usano `pretrained=False` per `UNetResNet34` e `PerceptualLoss`, restando offline e deterministici.)*

---

## 7. Ambiente e Cosa Resta da Eseguire

- Nel repository non era presente un ambiente virtuale funzionante: è stato creato `.venv` (ignorato da git) con Python 3.13 e **PyTorch CPU**, `torchvision`, `scikit-image`, `pytest`, `pandas`, `scipy`, `matplotlib`, `pyyaml`, `tqdm`. Per l'addestramento su GPU installare la build CUDA di PyTorch.
- **Calcolo dei pesi di rebalancing**: richiede le immagini reali scaricate nello Step 2 (`data/raw/`); da lanciare con il comando CLI del §3.4 prima del training con la loss di classificazione. Sono sufficienti pochi minuti su 4.000 immagini.
- **Step 5** (Training Engine & Fase 1) userà `build_loss` + `head_type_for_loss` per istanziare modello e loss corretti dai file YAML.
