# Vis4AI & AI4Vis: Behavioral & Mechanistic Analysis of a Fashion-MNIST CNN

An end-to-end visualization study of [`tsilva/fashion-mnist-classifier-cnn`](https://huggingface.co/tsilva/fashion-mnist-classifier-cnn) evaluated on the **Fashion-MNIST** test dataset ($N = 10,000$) across controlled visual corruptions (`clean`, `blur`, `brighten`, `darken`).

* **Phase I (Black-Box Behavior):** Investigated systematic error patterns, confidence shifts, and class-level failure modes from inputs and outputs alone.
* **Phase II (White-Box Internals):** Opened the network (`features[19]` $7\times7\times256$ activations/gradients and `pool` $256\text{-D}$ embeddings) using **Grad-CAM**, **t-SNE**, and **cosine $k$-NN** to explain *why* specific classes collapse under corruption.

---

## Repository Structure

```text
├── phase1/
│   ├── ai-aided/                  # Phase I code & notebooks (Pair A)
│   └── human-only/                # Phase I code & notebooks (Pair B)
├── phase2/
│   ├── ai-aided/
│   │   ├── Phase_II_Internals.ipynb   # Grad-CAM, 256-D t-SNE/k-NN, hypothesis tests & interactive explorer
│   │   └── figures/
│   │       ├── p2_fig1_H1_coat_brighten_internals.png
│   │       └── p2_fig2_H2_trouser_blur_internals.png
│   └── human-only/                # Phase II code & notebooks (Pair A)
├── ai-interactions/
│   ├── phase1_interactions.md     # GenAI prompt & decision log (Phase I)
│   └── phase2_interactions.md     # GenAI prompt & decision log (Phase II)
├── ai_reflection_midpoint.md      # Midpoint GenAI reflection (Phase I)
├── ai_reflection_final.md         # Final GenAI reflection (Phase I & Phase II)
├── team-info.json                 # Team roster & pair assignments
├── workload.json                  # Contribution breakdown across phases
└── README.md
