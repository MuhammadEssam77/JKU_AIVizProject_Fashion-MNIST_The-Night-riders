# Phase II — GenAI Interaction Record (AI-Aided Pair)

* **Phase II AI-Aided Pair:**

| First and last name | Student ID |
|---|---|
| Hassan Gasser | K12455990 |
| Mohamed Abouelnasr | K12453145 |
---


* **Model & Dataset:** `tsilva/fashion-mnist-classifier-cnn` evaluated on Fashion-MNIST test set ($N = 10,000$)
* **GenAI Tool Used:** Google Gemini

---

## Key Interactions & Analytical Decisions

### 1. Designing the White-Box Hook & Multi-Technique Extraction Pipeline
* **Prompt / Goal:** Asked GenAI to inspect `modeling.py` and set up PyTorch forward/backward hooks to extract spatial feature maps and latent embeddings across the Phase I target corruptions (`clean`, `blur σ=2.5`, `brighten 2.5x`, `darken 0.2x`).
* **AI Suggestion:** Recommended hooking `model.features[19]` ($7\times7\times256$ conv layer) for **Grad-CAM** and `model.pool` ($256\text{-D}$ representation) for **t-SNE** and **cosine $k$-NN**, while disabling `inplace=True` on `nn.ReLU` layers to prevent backward-hook errors.
* **Outcome:** **Accepted.** Extracting both spatial attribution and 256-D latent embeddings across all 40,000 passes enabled systematic subgroup comparisons (`Survived` vs. `Collapsed`) rather than cherry-picking individual examples.

### 2. Quantifying Spatial Focus Shifts (`center_seam_ratio` vs. `border_ratio`)
* **Prompt / Goal:** Requested a quantitative spatial metric on the $7\times7$ Grad-CAM grid to test whether corruptions shift model attention away from interior garment seams toward outer contours.
* **AI Suggestion:** Defined two complementary binary masks (`center_mask[1:6, 2:5]` for vertical seams/gaps and outer perimeter `border_mask` for silhouette contours) and aggregated activation ratios per image.
* **Outcome:** **Accepted.** Revealed a global blur shift (`center_seam_ratio` drops by 4.8 percentage points from `0.6235` to `0.5756`; `border_ratio` rises from `0.1612` to `0.1992`).

### 3. Hypothesis Testing & Empirical Refinement of H2 (`Trouser → Dress`)
* **Prompt / Goal:** Formulated two hypotheses from Phase I error pairs—**H1:** `Brighten (2.5x)` clips coat seams causing `Coat → Pullover`; **H2:** `Blur (σ=2.5)` blurs trouser leg boundaries causing `Trouser → Dress`—and generated 4-panel diagnostic charts (t-SNE, $15$-NN neighbor purity, Grad-CAM spatial shift, and mean Grad-CAM overlays).
* **AI Suggestion & Refinement:**
  * On **H1**, the data confirmed the initial hypothesis (`center_seam_ratio` fell from `0.65` to `0.53`, and $15$-NN clean neighbors flipped from `83.4% Coat` to `79.7% Pullover`).
  * On **H2**, GenAI initially drafted a plot callout assuming `center_seam_ratio` also dropped (`"Inner leg-gap focus drops"`). However, inspecting the computed summary table showed `center_seam_ratio` **rose from `0.48` (survived) to `0.71` (collapsed)** while `border_ratio` remained flat (`0.17` vs. `0.16`).
* **Outcome:** **Modified & Refined.** We corrected the H2 plot annotation and re-interpreted the Grad-CAM overlay: blurring fills in the dark vertical gap between trouser legs into a continuous central strip that mimics a solid dress skirt.

### 4. Publication Layout Polish & Interactive Explorer Widget
* **Prompt / Goal:** Asked GenAI to fix overlapping text/legends in the 4-panel plots and build an interactive sample explorer for drill-down inspection and the presentation demo.
* **AI Suggestion:** Adjusted `ylim` spacing and legend layout, and generated an `ipywidgets` dashboard (`Track`, `True Class`, `Group`, `Sample #`) displaying an 8-panel strip (Clean image, Corrupted image + confidence, Grad-CAM overlay, and Top-5 nearest clean neighbors in 256-D space).
* **Outcome:** **Accepted with correction.** During one revision, the AI omitted the interactive widget block when updating the plotting cell; we prompted it to merge both back into a single self-contained cell.
