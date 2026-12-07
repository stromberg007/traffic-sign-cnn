# Traffic Sign Classification (CNN): build plan

A convolutional neural network that recognises **43 classes of German traffic signs** from a photo. It is trained on **GTSRB** with honest **train / validation / test** splits, and it runs in the browser so visitors can try it on the portfolio. Rebuilt from scratch as a portfolio-grade project for Rakshith KS.

> **Source of truth.** What the portfolio says about the original project: an AI traffic-sign classifier for autonomous driving, a CNN trained on GTSRB, with preprocessing, data augmentation, real-time prediction and an interactive interface, reported at 97.95% test accuracy. That figure was never reproduced from code, so the rebuild measures its own and the portfolio reports only the new number.

---

## 1. Goals and success criteria

| Goal | How we know it's done |
|---|---|
| Accurate classifier | **≥ 97% accuracy on the official GTSRB test set** (12,630 images), measured once, after model selection |
| Honest evaluation | Three separate sets: train, validation (for model and epoch selection) and test (touched once). The validation split is **by physical sign (track)**, not by image, so near-duplicate frames can't leak |
| Properly trained | Many epochs (target 40, with early stopping on validation loss), with every epoch's train and validation loss and accuracy logged |
| Understandable results | Learning curves, a confusion matrix, per-class accuracy, the most-confused pairs and a gallery of mistakes |
| Real-time prediction | Single-image inference < 20 ms on a laptop CPU; an in-browser demo with ONNX Runtime Web |
| Reproducible | Fixed seeds, pinned requirements, one command per step, metrics saved as JSON/CSV |

**Out of scope (v1):** sign detection in full road scenes (this classifies a cropped sign), video, non-German signs.

---

## 2. Dataset

**GTSRB**, the German Traffic Sign Recognition Benchmark (Stallkamp et al., IJCNN 2011), from the official archive at `sid.erda.dk` (the same files torchvision downloads).

| Set | Source | Size | Use |
|---|---|---|---|
| **Train** | Official training set, ~85% of tracks | ~33,000 images | Fit the weights |
| **Validation** | Official training set, ~15% of tracks per class, held out | ~6,000 images | Choose the epoch and settings, early stopping |
| **Test** | Official test set + `GT-final_test.csv` labels | 12,630 images | Final score, used once |

- **Why split by track:** GTSRB training images come in tracks of ~30 frames of the same physical sign. A random image split puts near-identical frames in both train and validation and inflates validation accuracy. File names encode the track (`<track>_<frame>.ppm`), so whole tracks go to one side.
- **Class imbalance:** classes range from ~200 to ~2,200 training images. Report per-class accuracy, and use a class-balanced sampler only if the rare classes lag.
- **Low disk:** read images straight from the zip files, crop to the provided ROI, resize to 48×48 and cache as compressed NumPy arrays (~0.3 GB). Raw zips can be deleted after caching.

---

## 3. Model and training (decisions)

| Area | Choice | Why |
|---|---|---|
| Framework | **PyTorch** (+ torchvision), Apple Silicon **MPS** backend when available, CPU fallback | Standard, fast on a Mac |
| Input | RGB 48×48, crop to the annotated sign ROI, normalise with train-set mean/std | Signs are small; 48 px keeps detail and stays fast |
| Architecture | Compact CNN: 3 blocks of (Conv-BN-ReLU ×2 → MaxPool → Dropout) with 32/64/128 filters, then global average pooling → Dropout → Linear(43). ~0.3–0.6 M parameters | Small enough for the browser, strong enough for 97%+ |
| Augmentation (train only) | Random affine (±12° rotation, ±10% shift, 0.9–1.1 scale, small shear), colour jitter (brightness, contrast, saturation), slight blur. **No flips** (they change sign meaning, e.g. left/right turn) | Robust to angle, light and blur |
| Loss | Cross-entropy with label smoothing 0.05 | Better calibrated |
| Optimiser | AdamW (lr 3e-3, weight decay 1e-4) with OneCycle schedule | Fast, stable convergence |
| Epochs | **40 max**, batch 128, early stopping (patience 8 on validation loss); keep the best validation checkpoint | "Run a bunch of epochs" without overfitting |
| Seeds | Fixed (Python, NumPy, torch) | Reproducible |

---

## 4. Evaluation

Run on the **test set once**, with the best-validation checkpoint:
- overall accuracy, macro F1, top-3 accuracy
- per-class precision, recall and accuracy (table + bar chart)
- 43×43 confusion matrix (normalised heatmap) and the top confused pairs
- a grid of misclassified test images with true vs predicted labels
- inference speed (ms/image on CPU, batch 1)
- learning curves: train vs validation loss and accuracy per epoch

All numbers go to `results/metrics.json`, `results/history.csv` and `results/per_class.csv`; charts to `results/figures/`.

---

## 5. Project layout

```
traffic-sign-cnn/
  plan.md, prompt.md, README.md, requirements.txt
  src/
    data.py        download, ROI crop + resize from the zips, track-based split, cache
    model.py       TrafficSignNet
    train.py       training loop, logging, early stopping, checkpoint
    evaluate.py    test metrics, confusion matrix, per-class, mistakes, speed
    export.py      ONNX export + check against PyTorch outputs
    classes.py     43 class names
  data/            (git-ignored) raw zips and cached arrays
  models/          best.pt, traffic_sign.onnx
  results/         metrics.json, history.csv, per_class.csv, figures/
  demo/            index.html: in-browser classifier (ONNX Runtime Web) + sample test images
  tests/           unit tests: shapes, split has no track overlap, labels in range, ONNX matches PyTorch
```

---

## 6. Milestones

| # | Milestone | Acceptance |
|---|---|---|
| 1 | Environment + data | GTSRB downloaded, cached; split counts printed; **no track appears in both train and validation** (test passes) |
| 2 | Model + training | 40-epoch run (or early stop) finishes; history logged; best checkpoint saved |
| 3 | Evaluation | Test accuracy ≥ 97%; all charts and tables saved |
| 4 | Export + demo | ONNX output matches PyTorch (max abs diff < 1e-4); demo classifies sample images in the browser |
| 5 | Docs + portfolio | README with real numbers; portfolio entry updated with measured results, charts and the demo |

---

## 7. Portfolio integration (RKS / 26 site)

- Update `traffic-sign-classification-cnn` in `src/data/seed-projects.json` with what was built and **only measured numbers**, replacing the old unreproduced 97.95%.
- Screenshots: learning curves, confusion matrix, per-class accuracy, the demo.
- Playable demo at `/demos/traffic-signs/index.html` (ONNX model + ~40 sample test images, < 5 MB), embedded like SmartCart.

## 8. Risks

| Risk | Mitigation |
|---|---|
| Leaky validation | Track-based split + a test that checks it |
| Overfitting | Augmentation, dropout, weight decay, early stopping on validation |
| Little disk space | Read from zips, cache small arrays, delete raw files |
| MPS quirks | CPU fallback; same seed and code path |
| Accuracy lower than the old claim | Report the real number; it replaces the old one either way |
