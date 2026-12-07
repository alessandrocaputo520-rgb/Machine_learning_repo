# Step 3 — Architettura U-Net con Encoder ResNet-34 Pretrained

Questo documento riassume tutto ciò che è stato implementato e verificato nello **Step 3** di [implementation_plan.md](implementation_plan.md), in aderenza alla Sezione 3.1 e alla Sezione 4 della proposta di progetto (*Project 2.17 – Automatic Image Colorization*).

---

## 1. Panoramica dei File Creati / Aggiornati

| File | Ruolo |
| :--- | :--- |
| [src/models/unet_resnet34.py](src/models/unet_resnet34.py) | Implementazione di `UNetResNet34`, `ConvBlock` e `DecoderBlock` con encoder ResNet-34 pretrained, bottleneck, decoder simmetrico a 5 blocchi e doppia output head. |
| [src/models/__init__.py](src/models/__init__.py) | Esporta `UNetResNet34`, `ConvBlock` e `DecoderBlock` dal package `src.models`. |
| [tests/test_unet_resnet34.py](tests/test_unet_resnet34.py) | Suite di unit test per verificare shape intermedie e finali su `128×128` e `256×256`, head regressione/classificazione, opzioni di adattamento/upsampling, `param_groups`, trasferimento pesi Fase 1 → Fase 2 e flusso dei gradienti. |

---

## 2. Dettaglio dell'Architettura (`UNetResNet34`)

La rete è interamente convoluzionale (compatibile con il trasferimento diretto dei pesi da `128×128` in Fase 1 a `256×256` in Fase 2) e accetta in input tensori `(B, 1, H, W)` con `H, W` multipli di `32`:

1. **Input Adaptation (`1 → 3` canali):**
   - `input_adaptation="conv1x1"` (default): `Conv2d(1, 3, kernel_size=1)` apprendibile.
   - `input_adaptation="repeat"`: replicazione su 3 canali `x.repeat(1, 3, 1, 1)`.
2. **Encoder ResNet-34 (`torchvision.models.resnet34`, esclusi `avgpool` e `fc`):**
   - **Stem (`skip1`):** `Conv 7×7 (stride=2)` → `BatchNorm2d` → `ReLU` → `(B, 64, H/2, W/2)`.
   - **Stage 1 (`skip2`):** `MaxPool 3×3 (stride=2)` + `layer1` → `(B, 64, H/4, W/4)`.
   - **Stage 2 (`skip3`):** `layer2` → `(B, 128, H/8, W/8)`.
   - **Stage 3 (`skip4`):** `layer3` → `(B, 256, H/16, W/16)`.
   - **Stage 4:** `layer4` → `(B, 512, H/32, W/32)`.
3. **Bottleneck (`H/32 × W/32`):**
   - `ConvBlock(512, 512)` con 2× (`Conv2d 3×3` + `BatchNorm2d` + `LeakyReLU(0.2)`).
4. **Decoder Simmetrico (5 blocchi):**
   - Upsampling $\times 2$ configurabile via `upsample_mode`: `"bilinear"` (`Upsample(..., align_corners=False)`) oppure `"transpose"` (`ConvTranspose2d(..., kernel_size=2, stride=2)`).
   - `decoder1` (`512 + 256 → 256`), `decoder2` (`256 + 128 → 128`), `decoder3` (`128 + 64 → 64`), `decoder4` (`64 + 64 → 64`), `decoder5` (`64 → final_decoder_channels`, default `32`, con `Conv 3×3 + ReLU`).
5. **Output Head configurabile (`head_type`):**
   - `"regression"`: `Conv2d(final_decoder_channels, 2, kernel_size=1)` + `Tanh()` → $(\hat{a}, \hat{b}) \in [-1, 1]$.
   - `"classification"`: `Conv2d(final_decoder_channels, num_classes, kernel_size=1)` → logits su `num_classes` bin colore (default `313`, senza `Tanh`).
6. **Gruppi di Parametri Differenziati (`get_param_groups`):**
   - Separa senza sovrapposizioni i parametri dell'`encoder` (`stem` + `encoder_stage1..4`) da quelli del `decoder` (`input_adapter`, `bottleneck`, `decoder1..5`, `head`) per il training con `AdamW` a learning rate differenziati.

---

## 3. Verifiche e Test Eseguiti

Eseguendo `MPLBACKEND=Agg .venv\Scripts\python.exe -m pytest -v`, tutti i **29/29 test** della suite sono passati (`11` di `test_color_utils.py`, `7` di `test_data_pipeline.py`, `11` nuovi casi di `test_unet_resnet34.py`):

- Verifica delle 12 shape intermedie e dell'output `(B, 2, H, W)` in `[-1, 1]` su `128×128` e `256×256` (`test_unet_intermediate_and_regression_output_shapes`).
- Verifica della head di classificazione `(B, 313, H, W)` senza `Tanh` su `128×128` e `256×256` (`test_unet_classification_head_shapes_and_unbounded_logits`).
- Verifica di tutte le combinazioni `input_adaptation` (`conv1x1`, `repeat`) × `upsample_mode` (`bilinear`, `transpose`).
- Verifica della partizione completa e disgiunta dei parametri in `get_param_groups` (`test_differentiated_optimizer_param_groups_cover_all_params`).
- Verifica del trasferimento pesi `128×128 → 256×256` via `load_state_dict` e backpropagation fino a `input_adapter`, `stem`, `bottleneck`, `decoder1` e `head` (`test_phase1_to_phase2_weight_transfer_and_gradient_flow`).
- Verifica degli errori `ValueError` su configurazioni o shape di input non valide (`test_invalid_inputs_and_configs_raise_value_error`).

*(Nota: i test unitari istanziano `UNetResNet34(..., pretrained=False)` per restare offline e deterministici; al primo training con `pretrained=True` PyTorch scaricherà automaticamente `ResNet34_Weights.IMAGENET1K_V1`.)*
