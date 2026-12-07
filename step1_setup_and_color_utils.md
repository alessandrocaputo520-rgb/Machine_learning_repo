# Step 1 — Setup Progetto & Color Utils (CIE Lab)

Questo documento riassume tutto ciò che è stato implementato e verificato nello **Step 1** di [implementation_plan.md](implementation_plan.md), in aderenza alla Sezione 2 e alla Sezione 3.1 della proposta di progetto (*Project 2.17 – Automatic Image Colorization*).

---

## 1. Struttura del Repository e File di Setup

Sono state create tutte le cartelle previste dal piano operativo insieme ai file di configurazione iniziale e ai package Python sotto `src/`:

| Percorso | Ruolo |
| :--- | :--- |
| [requirements.txt](requirements.txt) | Dipendenze del progetto (`torch`, `torchvision`, `fiftyone`, `scikit-image`, `Pillow`, `opencv-python`, `torchmetrics`, `numpy`, `pandas`, `scipy`, `PyYAML`, `matplotlib`, `tqdm`, `pytest`). |
| [.gitignore](.gitignore) | Esclude da Git cache Python/pytest, ambienti virtuali, immagini grezze (`data/raw/`), checkpoint e output pesanti mantenendo tracciati codice, config e manifest CSV degli split. |
| `configs/` | Cartella destinata ai file YAML per Fase 1 (`128×128`) e Fase 2 (`256×256`). |
| `data/raw/`, `data/splits/`, `data/ab_gamut_stats/` | Cartelle dati per immagini scaricate, manifest fissi `train/val/test` e statistiche del gamut `ab` quantizzato. |
| `scripts/`, `checkpoints/`, `outputs/`, `tests/` | Cartelle per entry point CLI, pesi salvati, metriche/confronti visivi e unit test. |
| [src/__init__.py](src/__init__.py) (+ `__init__.py` in `data/`, `models/`, `losses/`, `training/`, `evaluation/`) | Rende `src` un package Python importabile in modo pulito in tutti gli script e nei test. |
| [src/data/color_utils.py](src/data/color_utils.py) | Conversioni sRGB ↔ CIE Lab (D65) in NumPy e PyTorch differenziabile + normalizzazione/unnormalizzazione in `[-1, 1]`. |
| [tests/test_color_utils.py](tests/test_color_utils.py) | Unit test su normalizzazione, punti di riferimento D65, round-trip, parità NumPy/PyTorch e stabilità dei gradienti. |

---

## 2. Dettaglio delle Funzionalità (`src/data/color_utils.py`)

### 2.1 Normalizzazione e Unnormalizzazione (`[-1, 1]`)
Secondo la Sezione 2 della proposta, il modello riceve il canale di luminanza $L \in [0, 100]$ normalizzato in $[-1, 1]$ e predice i canali di crominanza $a, b \in [-128, 127]$ normalizzati in $[-1, 1]$ (coerente con l'uscita finale `Tanh` del decoder):

- **Lightness ($L$):**
  - `normalize_l(l_channel)`: mappa $[0, 100] \rightarrow [-1, 1]$ tramite $\frac{L}{50} - 1$ (clampato in $[-1, 1]$).
  - `unnormalize_l(l_norm)`: mappa $[-1, 1] \rightarrow [0, 100]$ tramite $(L_{\text{norm}} + 1) \cdot 50$ (clampato in $[0, 100]$).
- **Chrominance ($a, b$):**
  - `normalize_ab(ab_channels)`: scala simmetricamente per `128.0` ($\frac{a}{128}, \frac{b}{128}$, clampato in $[-1, 1]$), garantendo che il grigio neutro $(a=0, b=0)$ corrisponda esattamente a `0.0`.
  - `unnormalize_ab(ab_norm)`: scala per `128.0` e clampa in $[-128, 127]$.
- **Intero tensore Lab (`3` canali):**
  - `normalize_lab(lab, channel_axis=...)` e `unnormalize_lab(lab_norm, channel_axis=...)` funzionano sia su `np.ndarray` sia su `torch.Tensor`.

### 2.2 Conversioni sRGB ↔ CIE Lab (Illuminante D65 / 2°)
Implementate con le trasformazioni colorimetriche standard sRGB ↔ CIE XYZ (D65) ↔ CIE Lab senza dipendenze esterne oltre a NumPy e PyTorch:

- **Backend NumPy (channel-last `(H, W, 3)` o `(N, H, W, 3)`):**
  - `rgb_to_lab_np(rgb)`: accetta immagini `float32` in `[0, 1]` o `uint8` in `[0, 255]` e restituisce `float32` con $L \in [0, 100]$ e $a, b \in [-128, 127]$.
  - `lab_to_rgb_np(lab)`: ricostruisce sRGB `float32` clampato in `[0, 1]`.
  - `recombine_lab_to_rgb_np(l_norm, ab_norm)`: unnormalizza $(L_{\text{norm}}, ab_{\text{norm}}) \in [-1, 1]$ e converte direttamente in sRGB `[0, 1]`.
- **Backend PyTorch differenziabile (channel-first `(3, H, W)` o `(B, 3, H, W)`):**
  - `rgb_to_lab_torch(rgb)` e `lab_to_rgb_torch(lab)`: conversioni vettorizzate in `float32` con protezione numerica (`clamp(..., min=1e-12)`) sulle basi delle potenze frazionarie così da evitare `NaN`/`Inf` nei gradienti in backpropagation.
  - `recombine_lab_to_rgb_torch(l_norm, ab_norm)`: ricompone input $L$ e predizione $(\hat{a}, \hat{b})$ in sRGB `[0, 1]` mantenendo attivo il grafo dei gradienti (necessario per la **Perceptual Loss VGG-16** nello Step 4 e per l'inferenza/valutazione).

---

## 3. Verifiche Ambientali e Test Eseguiti

### 3.1 Ambiente Python Verificato
Nel workspace è risultato disponibile **Python 3.12.10** con:
- `torch 2.6.0+cu124` (`cuda: True`)
- `torchvision 0.21.0+cu124`
- `numpy 2.4.3`
- `opencv-python`, `pillow`, `matplotlib`, `PyYAML`, `pytest 8.3.5`

*(I restanti pacchetti presenti in [requirements.txt](requirements.txt), come `fiftyone`, `scikit-image`, `torchmetrics`, `pandas`, `scipy` e `tqdm`, andranno installati prima di eseguire il download reale o il training/valutazione.)*

### 3.2 Unit Test (`tests/test_color_utils.py`)
Sono stati implementati **11 unit test** eseguiti con `python -m pytest -v tests/test_color_utils.py` (tutti **11/11 passati**):
1. `test_l_normalization_boundaries_and_roundtrip`: verifica estremi `[0, 50, 100]` ↔ `[-1, 0, 1]` su NumPy e PyTorch.
2. `test_ab_normalization_preserves_zero_and_range`: verifica `0 -> 0.0` e limiti `[-128, 127]` ↔ `[-1, 1]`.
3. `test_d65_anchor_colors_np_and_torch`: verifica nero `(0,0,0) -> (0,0,0)`, grigio medio `(0.5,0.5,0.5) -> a≈0, b≈0` e bianco `(1,1,1) -> (100,0,0)`.
4. `test_roundtrip_rgb_lab_norm_unnorm_rgb_np` (`(32, 32, 3)` e `(4, 16, 16, 3)`): verifica il round-trip completo `RGB -> Lab -> norm -> unnorm -> RGB` con tolleranza `1e-4`.
5. `test_uint8_input_roundtrip_np`: verifica il round-trip da immagini `uint8`.
6. `test_roundtrip_rgb_lab_norm_unnorm_rgb_torch` (`(3, 32, 32)` e `(4, 3, 16, 16)`): verifica il round-trip su tensori PyTorch 3D e 4D.
7. `test_numpy_torch_parity`: verifica la coerenza numerica tra conversioni NumPy e PyTorch.
8. `test_differentiable_lab_to_rgb_gradients_stable`: verifica il flusso dei gradienti rispetto a $(\hat{a}, \hat{b})$ includendo pixel neri/bianchi estremi (nessun `NaN`/`Inf`).
9. `test_invalid_shapes_raise_value_error`: verifica il sollevamento di `ValueError` su tensori/array con numero di canali errato.
