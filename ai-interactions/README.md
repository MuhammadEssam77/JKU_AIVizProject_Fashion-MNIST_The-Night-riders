# Vis4AI & AI4Vis: Behavioral & Mechanistic Analysis of a Fashion-MNIST CNN

An end-to-end visualization study of [`tsilva/fashion-mnist-classifier-cnn`](https://huggingface.co/tsilva/fashion-mnist-classifier-cnn) evaluated on the **Fashion-MNIST** test dataset ($N = 10,000$) across controlled visual corruptions (`clean`, `blur`, `brighten`, `darken`).

* **Phase I (Black-Box Behavior):** Investigated systematic error patterns, confidence shifts, and class-level failure modes from inputs and outputs alone.
* **Phase II (White-Box Internals):** Opened the network (`features[19]` $7\times7\times256$ activations/gradients and `pool` $256\text{-D}$ embeddings) using **Grad-CAM**, **t-SNE**, and **cosine $k$-NN** to explain *why* specific classes collapse under corruption.

---

## Repository Structure

```text
├── phase1/
│   ├── ai-aided/                      # Phase I code & notebooks (Pair A)
│   └── human-only/                    # Phase I code & notebooks (Pair B)
├── phase2/
│   ├── ai-aided/
│   │   ├── Phase_II_Internals.ipynb   # Grad-CAM, 256-D t-SNE/k-NN, hypothesis tests & interactive explorer
│   │   └── figures/
│   │       ├── p2_fig1_H1_coat_brighten_internals.png
│   │       └── p2_fig2_H2_trouser_blur_internals.png
│   └── human-only/                    # Phase II code & notebooks (Pair A)
├── ai-interactions/
│   ├── phase1_interactions.md         # GenAI prompt & decision log (Phase I)
│   └── phase2_interactions.md         # GenAI prompt & decision log (Phase II)
├── ai_reflection_midpoint.md          # Midpoint GenAI reflection (Phase I)
├── ai_reflection_final.md             # Final GenAI reflection (Phase I & Phase II)
├── team-info.json                     # Team roster & pair assignments
├── workload.json                      # Contribution breakdown across phases
└── README.md
```

---

## Phase II (AI-Aided Pair) Key Findings

We extracted internal representations across **40,000 forward/backward passes** ($10,000$ test images $\times$ $4$ conditions: `clean`, `blur σ=2.5`, `brighten 2.5x`, `darken 0.2x`):

| Condition | Top-1 Accuracy | Mean Center/Seam Grad-CAM Ratio | Mean Outer Border Grad-CAM Ratio |
| :--- | :---: | :---: | :---: |
| **Clean (baseline)** | 94.76% | 0.6235 | 0.1612 |
| **Brighten (2.5x)** | 81.82% | 0.5982 | 0.1711 |
| **Darken (0.2x)** | 80.33% | 0.6280 | 0.1497 |
| **Blur (σ = 2.5)** | 55.35% | 0.5756 | 0.1992 |

### 1. Global Blur Shift
Under severe blur ($\sigma = 2.5$), fine interior textures and seams are washed out, causing mean central Grad-CAM attention (`center_seam_ratio`) to drop by **4.8 percentage points** ($62.35\% \rightarrow 57.56\%$) while outer border reliance (`border_ratio`) rises from $16.12\%$ to $19.92\%$.

### 2. Hypothesis 1 (Confirmed): Brighten ($2.5\times$) Erases Coat Seams $\rightarrow$ `Pullover`
* **Accuracy Collapse:** `Coat` accuracy drops from **94.0%** to **16.5%**, with **663 / 1,000** coats predicted as `Pullover` (mean confidence `0.799`).
* **Representation Shift (256-D):** Cosine $15$-NN neighbors in clean space flip from **83.4% Coat / 3.8% Pullover** (survived) to **3.7% Coat / 79.7% Pullover** (collapsed).
* **Spatial Shift (Grad-CAM):** Pixel clipping washes out vertical coat seams/buttons, dropping mean center-seam attention from **0.65** (survived) to **0.53** (collapsed) while outer border attention rises from **0.16** to **0.21**.

![H1 Coat Brighten Internals](phase2/ai-aided/figures/p2_fig1_H1_coat_brighten_internals.png)

### 3. Hypothesis 2 (Refined): Blur ($\sigma = 2.5$) Smears Trouser Leg Gap $\rightarrow$ `Dress`
* **Accuracy Collapse:** `Trouser` accuracy drops from **99.3%** to **36.4%**, with **482 / 1,000** trousers predicted as `Dress`.
* **Representation Shift (256-D):** Cosine $15$-NN neighbors in clean space flip from **69.2% Trouser / 19.5% Dress** (survived) to **8.3% Trouser / 69.9% Dress** (collapsed).
* **Spatial Shift (Grad-CAM):** Contrary to our initial expectation that center attention would drop, mean center-seam Grad-CAM share **rises from 0.48 (survived) to 0.71 (collapsed)** while outer border share stays flat (`0.17` vs. `0.16`). Blurring fills in the dark vertical gap between trouser legs, creating a continuous central region that mimics a solid dress skirt.

![H2 Trouser Blur Internals](phase2/ai-aided/figures/p2_fig2_H2_trouser_blur_internals.png)

---

## Running the Phase II Notebook
1. Open `phase2/ai-aided/Phase_II_Internals.ipynb` in Google Colab (T4 GPU recommended).
2. Run all cells sequentially to download the Hugging Face model checkpoint, extract hooks (`features[19]` and `pool`), reproduce the 4-panel hypothesis figures, and launch the **Interactive Phase II Explorer** (`ipywidgets` dashboard inspecting clean image, corrupted image, Grad-CAM overlay, and top-5 256-D clean neighbors per sample).
