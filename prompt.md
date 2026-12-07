# Prompt: build the Traffic Sign Classification CNN

Paste everything below the line into a Claude Code session opened in this folder (it contains `plan.md`).

---

You are building a **traffic sign classifier**: a CNN trained on **GTSRB** (43 classes), evaluated honestly with separate **train, validation and test** sets, exported to ONNX and runnable in the browser. It is a portfolio project for Rakshith KS, so honest numbers and clear documentation matter as much as accuracy.

`plan.md` is the source of truth. Read it fully first and follow its decisions (dataset splits, model, training settings, evaluation, layout, milestones). If you think the plan is wrong, say why and ask before deviating.

## How to work

1. Restate the plan in 5–8 bullets, then start Milestone 1.
2. Work milestone by milestone (`plan.md` §6). After each one: run the unit tests, report what was built and what you measured, and commit with a clear message. Never push unless asked.
3. Use the installed library versions' docs (PyTorch, torchvision, ONNX Runtime), not memory.
4. Run long jobs (training) in the background, log every epoch to a file, and check on it rather than blocking.

## Hard rules

- **Three sets, used properly:** train fits the weights; validation chooses the epoch and settings; the **test set is used once**, at the end, with the best-validation checkpoint. Never tune on test results.
- **Split validation by track**, not by image, and prove it with a test (no track id on both sides).
- **Many epochs:** up to 40 with early stopping on validation loss (patience 8). Log train/validation loss and accuracy for every epoch.
- **No horizontal flips** in augmentation.
- **Honesty:** report only numbers you measured, with the set they come from. If the test accuracy is below target, say so and explain the gap.
- **Reproducible:** fixed seeds, pinned `requirements.txt`, one command per step, metrics saved as files.
- **Small footprint:** the disk is nearly full. Read images straight from the zips, cache compact arrays, keep `data/` out of git.
- **Licence:** credit GTSRB (Stallkamp et al., 2011) in the README and the demo.

## Deliverables

- `src/` code, `tests/`, `requirements.txt`.
- `results/`: `metrics.json`, `history.csv`, `per_class.csv`, `figures/` (learning curves, confusion matrix, per-class accuracy, mistakes grid).
- `models/best.pt` and `models/traffic_sign.onnx` (verified against PyTorch).
- `demo/index.html`: pick or upload a sign image and see the top-3 predictions, running fully in the browser.
- `README.md`: what it is, dataset and splits, model, training setup, results tables and charts, how to run each step, limitations.

## Done means

All milestones accepted, tests passing, test accuracy reported from a single final evaluation, and the portfolio entry updated with the measured results and the demo.
