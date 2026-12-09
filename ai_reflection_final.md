# Final Reflection on Generative AI Usage (AI4Vis)

* **Phase I AI-Aided Pair:** [Phase I Member 1 First Last] (`[Student ID]`), [Phase I Member 2 First Last] (`[Student ID]`)
* **Phase II AI-Aided Pair:** [Phase II Member 1 First Last] (`[Student ID]`), [Phase II Member 2 First Last] (`[Student ID]`)

---

## 1. Phase I Summary (Black-Box Behavioral Analysis)
*(Paste or briefly summarize your key lessons from `ai_reflection_midpoint.md` here—e.g., how GenAI helped rapidly prototype corruption sweeps and confusion matrices, and what manual verification was required.)*

---

## 2. Phase II Reflection (White-Box Model Internals)

### Strengths of GenAI Assistance
1. **Accelerated Multi-Technique Implementation:** Writing PyTorch forward/backward hooks for Grad-CAM alongside cosine $15$-NN and PCA+t-SNE projections across 40,000 samples took minutes rather than hours, leaving more time to test targeted hypotheses (`Coat → Pullover` and `Trouser → Dress`) and build an interactive `ipywidgets` drill-down dashboard.
2. **Cohesive Multi-View Visual Encodings:** GenAI helped structure 4-panel comparative figures that directly link 256-D latent space drift (t-SNE + $k$-NN bar charts) with spatial feature attribution (Grad-CAM ratios + mean heatmap overlays) in one view.

### Failure Patterns Observed During AI-Assisted Analysis
1. **Narrative-Data Mismatch (Annotation Confirmation Bias):** When drafting annotations for Hypothesis 2 (`Trouser → Dress` under blur), GenAI carried over the H1 explanation ("center focus drops") into the H2 plot label even though its own computed table showed `center_seam_ratio` **increased** from `0.48` to `0.71`.
2. **Chart Layout Collisions:** Initial Matplotlib figures had text callout boxes overlapping legends on tall bar charts (`ylim` bounds too tight), requiring explicit coordinate tuning.
3. **Code Regressions Across Revisions:** When refining the static plotting cell, GenAI accidentally removed the interactive `ipywidgets` explorer at the bottom of the cell until explicitly instructed to preserve both together.

### Emerging Best Practices for AI4Vis
* **Verify Every AI Plot Caption Against Raw Data Tables:** Treat AI-generated interpretations as hypotheses; always cross-check annotations against underlying pandas summary statistics.
* **Cache Intermediate Representations:** Saving extracted tensors (`embeddings.npy`, `gradcams.npy`, `p2_df.csv`) to disk decouples model inference from visual iteration, allowing fast refinement of charts and widgets.
* **Invest Saved Time in Interactivity:** Use GenAI's coding speed to build interactive filtering dashboards (`ipywidgets`) that let the team audit individual edge cases (e.g., high-confidence failures vs. survived outliers).

---

## 3. Role-Switch Synthesis: AI-Aided vs. Human-Only Pairs
* **Breadth & Interaction vs. Focused Deep-Dive:** *(Compare how the AI-aided pair covered broader multi-technique views and interactive widgets while the human-only pair approached their analysis.)*
* **Speed vs. Verification Overhead:** *(Note where GenAI saved implementation time vs. where debugging chart layouts, widget state, and H2 annotations required careful human verification.)*
* **Confidence in Conclusions:** *(Explain how combining Phase I behavioral patterns with Phase II white-box evidence—256-D $k$-NN flips + Grad-CAM heatmaps—increased confidence in why specific classes collapse.)*
