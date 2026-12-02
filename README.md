# GroundTruth

[![checks](https://github.com/martini-i/GroundTruth/actions/workflows/checks.yml/badge.svg)](https://github.com/martini-i/GroundTruth/actions/workflows/checks.yml)

**Slope Surface Indicator Classifier** — a CSUF independent-study research project.

GroundTruth reads a ground-level photograph of a slope and reports whether visible
surface indicators suggest potential instability: cracks, scarps, loose debris,
disturbed soil, undercutting, rockfall.

> It does **not** predict landslides or assess subsurface conditions. Stability
> depends on water content, bedding and loading history, none of which show in a
> photo. This is a research prototype, not a safety assessment.

---

## What it does

A frozen CLIP backbone with a small calibrated probe trained on labelled slope
photos. Sky and water are cropped out first. Photos it can't assess (indoors, too
dark, no ground visible) are rejected instead of scored.

There is a web app and an Android client. Both use the same backend.

---

## Running it

```bash
python -m venv venv
venv/Scripts/pip install -r backend/requirements.txt
venv/Scripts/uvicorn backend.main:app --port 8000
```

Add `--host 0.0.0.0` to reach it from a phone on the same network.

Build the web app with `npm --prefix frontend install && npm --prefix frontend run
build`; FastAPI then serves it on the same port. For the Android client see
[`android/README.md`](android/README.md).

Both vision models download from Hugging Face on first run.

To reproduce the reported numbers, install the pinned environment instead:
`venv/Scripts/pip install -r requirements.lock.txt`.

---

## Where the numbers are

Performance, dataset size and thresholds change with the data, so they aren't
written here. Look them up instead:

| question | where the answer lives |
|---|---|
| how accurate is it | `metrics.json`, or `GET /stats` |
| how big is the dataset | `python verify_dataset.py` |
| what are the decision thresholds | `model_utils.py`, returned by every `POST /predict` |
| what does a script do, and what flags | `python <script>.py --help` |
| which images does it get wrong | `python audit_errors.py` |
| how it does on new field photos | `python field_eval.py` (protocol in its `--help`) |
| do two people agree on the labels | `python blind_relabel.py` |

`python frozen_features.py` regenerates `metrics.json`. `python train_probe.py`
refits the deployed model.

---

## The four invariants

Breaking any of these gives wrong numbers without an error.

**1. Crop symmetry.** Images in `slope_dataset/` are stored already cropped. Run
new images through `crop_dataset_sky.py` before training.

**2. Site grouping.** Photos of the same location must share a `site_id` in
`labels.csv`, so they never end up on both sides of a CV split.

**3. Feature cache keying.** The feature cache is keyed on the file list plus each
file's size and modification time, not the file count. Otherwise a stale cache can
silently line up old features with new labels.

**4. Orientation.** Phone photos store portrait shots as landscape pixels plus an
EXIF rotation tag. Every loader applies the tag (`ImageOps.exif_transpose`), and
`crop_dataset_sky.py` bakes it into the pixels of dataset files. Until December
2026 nothing did, and three training images were read upside down.

`python verify_dataset.py` and `python -m pytest` check all four, and both run in
CI on every push.

---

## Known limitations

- **Surface only.** Two slopes that look the same can behave very differently
  underground.
- **Bare rock gets over-flagged.** Riprap, gabions, rock cuts and bedded cliffs are
  often marked unstable because rough rock texture looks like debris.
- **Scene shortcut.** Engineered slopes are mostly stable in this dataset, so scene
  type alone predicts most labels. `python experiments.py shortcut` checks the
  cells where scene type and label disagree; accuracy holds there, but the
  failing-engineered cell is still small.
- **Early warning signs are the weak spot.** Recall on cracks, creep and bulging
  walls is lower than on slopes that have already failed, and they are the
  smallest group in the dataset.
- **Indicator labels aren't blind.** Indicator categories were named after the
  stable/unstable label was set. New rows leave `primary_indicator` blank until it
  can be assigned without seeing the label.
- **Six images have no recorded origin.** They stay for training and to reproduce
  the results, but can't be redistributed; see `DATA_LICENSE.md`.
- **No field test yet.** Every number comes from cross-validation on curated
  photos. `field_eval.py` scores the field protocol once the photos exist.

---

## Acknowledgements

Dataset images are drawn from the author's field photography and Wikimedia Commons,
each under its own licence, recorded per image in `labels.csv`. See
[`DATA_LICENSE.md`](DATA_LICENSE.md). The code is under the MIT License
([`LICENSE`](LICENSE)).

Pretrained models: [CLIP](https://github.com/openai/CLIP) (OpenAI) and
[SegFormer](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512)
(NVIDIA, ADE20K).
