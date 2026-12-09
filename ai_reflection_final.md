# Final reflection on generative AI use

**The Night riders · Fashion-MNIST · AI & Visualization**

| Pair | Members and student IDs | Phase I | Phase II |
|---|---|---|---|
| Pair 1 | Youssef Hamad (K12453150), Ahmed Bakkar (K12438432) | AI-assisted with ChatGPT | Human-only |
| Pair 2 | Hassan Gasser (K12455990), Mohamed Abouelnasr (K12453145) | Human-only | AI-assisted with Gemini |

## Phase I · Finding the errors

**Pair 1, AI-assisted.** We started Phase I by using ChatGPT to plan how to test a pretrained CNN on Fashion-MNIST. It helped us turn the idea into a short sequence of steps. First we would test the original images, then change blur and brightness separately on the same 10,000 test images.

We got stuck on repeated checkpoint-loading errors. After getting the supplied loader to work, we still only got 36.44% accuracy on the original images. We checked the model card and corrected the normalization to a mean of 0.2860 and a standard deviation of 0.3530. The baseline then matched the reported 94.76%. That check mattered because any error in preprocessing would also affect every corruption test.

ChatGPT helped us choose what to look at. The accuracy curve showed a drop from 94.76% to 42.54% at our strongest blur setting. The confusion matrix showed which mistakes contributed to that drop. For example, the model classified 476 of 1,000 sandals as ankle boots. Viewing the same image at several blur levels let us inspect how its prediction changed.

**Comparison with Pair 2.** Pair 2 reached the same clean baseline independently. Their class-level plots and filterable error gallery let them select a particular confusion and inspect individual examples. At 2.5× brightness, 663 of 1,000 coats were classified as pullovers. Under strong blur, 482 of 1,000 trousers were classified as dresses. Both pairs identified blur as the most damaging change in their own tests. The pairs used different blur kernels and severity ranges, so their final accuracy values cannot isolate the effect of AI assistance.

## Phase II · Investigating why predictions changed

**Pair 2, AI-assisted.** Gemini helped us implement PyTorch hooks for Grad-CAM and extract a 256-dimensional feature vector for each image. We evaluated the same 10,000 images under four conditions. In each four-panel figure, we paired a 2D feature projection with counts of the 15 nearest clean neighbors, then showed which image regions contributed to the predicted class using Grad-CAM. Caching the activations and embeddings let us revise the figures and inspect individual examples without repeating inference.

Checking the captions changed our interpretation. For brightened coats, the central region accounted for 65% of Grad-CAM activation in correctly classified coats and 53% in coats classified as pullovers. Gemini carried that explanation over to blurred trousers. Our table showed the opposite pattern: the central share was 48% in correctly classified trousers and 71% in trousers classified as dresses. We corrected the caption. We also adjusted overlapping annotations and restored the interactive explorer after a plotting revision dropped it. Gemini helped us build the views quickly, but each revision still needed a check against both the numbers and the working notebook.

**Comparison with Pair 1.** Working without AI assistance, Pair 1 followed clothing images that were classified correctly on the clean input and then either changed class or stayed correct under blur. Their Grad-CAM averages showed that some spatial shifts also occurred in coats that stayed correct. They used PCA and UMAP to explore the features, then checked distances in the original 256-dimensional space. At strong blur, 93.6% of the 471 sandals that flipped to ankle boot were closer to the clean ankle-boot class average than to the clean sandal average. Among the 77 sandals that stayed correct, the corresponding figure was 0%. That comparison helped interpret a pattern that was hard to see in the 2D projection.

## What we learned from switching roles

The pairs’ visual choices shaped the questions they could answer. In Phase I, Pair 1’s accuracy curves showed when performance deteriorated. Pair 2’s gallery made it easy to select a recurring error and examine the images behind it. In Phase II, Pair 2 linked heatmaps to the nearest clean examples, while Pair 1 compared failed and still-correct images against clean class averages. Both approaches gave us a way to check an impression from a visualization against a numerical result.

Our most useful checks came at different points. In Phase I, reproducing the clean baseline exposed a preprocessing error before it affected the analysis. In Phase II, reading the two subgroup values aloud exposed a caption that reversed the finding. For future projects, we would keep both checks: verify the baseline before running the experiments, then verify every directional claim against the underlying table before presenting it.
