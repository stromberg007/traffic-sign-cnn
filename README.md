# Traffic Sign Classification (CNN)

A compact convolutional neural network that recognises **43 classes of German traffic signs**, trained on **GTSRB** with separate train, validation and test sets. It runs in the browser through ONNX Runtime Web.

**Result: 99.44% accuracy on the official GTSRB test set** (12,630 images, 71 mistakes), measured once with the best-validation checkpoint.

## Results

| Measure | Value | Set |
|---|---|---|
| Accuracy | **99.44%** | Test (12,630 images) |
| Macro F1 | 0.991 | Test |
| Top-3 accuracy | 99.83% | Test |
| Best validation accuracy | 99.73% (epoch 36 of 40) | Validation (4,110 images) |
| Inference speed | 0.65 ms / image (batch 1) | Apple M4 CPU |
| Model size | 293,003 parameters, 1.2 MB ONNX | |
| Training time | 9.7 min for 40 epochs | Apple M4 GPU (MPS) |

Hardest classes on the test set: Double bend (72.2%), Bumpy road (90.0%), Roundabout (97.8%). Most Double bend misses are one overexposed physical sign whose red border is washed out (see `results/figures/mistakes.png`).

![Learning curves](results/figures/learning_curves.png)

Full numbers: `results/metrics.json`, `results/per_class.csv`, `results/history.csv`, `results/train_summary.json`.

## Data and splits

GTSRB (Stallkamp et al., IJCNN 2011), downloaded from the official archive (`sid.erda.dk`), the version torchvision uses.

| Set | Images | How |
|---|---|---|
| Train | 22,530 (751 tracks) | Official training set minus validation tracks |
| Validation | 4,110 (137 tracks) | ~15% of each class's **tracks**, held out |
| Test | 12,630 | Official test set, used once |

GTSRB training images come in tracks of ~30 frames of the same physical sign, so the validation split keeps whole tracks together. A random split would put near-identical frames on both sides and inflate validation accuracy. `tests/test_project.py` checks that no track is in both sets.

Each image is cropped to its annotated sign box and resized to 48×48, read straight from the zip files and cached as a compressed NumPy file (~210 MB).

## Model and training

- **TrafficSignNet** (`src/model.py`): 3 blocks of (Conv-BN-ReLU ×2 → MaxPool → Dropout) with 32/64/128 filters, then global average pooling → Dropout → Linear(43).
- **Augmentation** (train only): random affine (±12° rotation, ±10% shift, 0.9–1.1 scale, shear), colour jitter, occasional blur. No flips, because mirroring changes a sign's meaning.
- **Training:** AdamW (lr 3e-3, weight decay 1e-4), one-cycle schedule, label smoothing 0.05, batch 128, 40 epochs. Early stopping (patience 8) on validation loss, counted only after the learning-rate peak. The best-validation checkpoint is kept.

## Run it

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.data          # download GTSRB, build splits and cache
.venv/bin/python -m src.train         # train (40 epochs)
.venv/bin/python -m src.evaluate      # test set metrics and charts (run once)
.venv/bin/python -m src.export        # ONNX export, checked against PyTorch
.venv/bin/python -m src.demo_assets   # copy the model and sample images to demo/
.venv/bin/python -m pytest
```

Or open `notebooks/traffic_sign_cnn.ipynb` in JupyterLab and run all cells. It shows the splits, sample images, learning curves, the test evaluation and predictions.

**Demo:** serve `demo/` with any static server (for example `python -m http.server -d demo`) and open it. Pick a test sign or upload a photo.

## Limitations

- It classifies a **cropped** sign. It does not find signs in a full road scene.
- Trained only on German signs (GTSRB); other countries' signs will often be misread.
- Uploaded photos are centre-cropped, so they work best when cropped close around one sign.

## Credits

Dataset: J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition", IJCNN 2011.
