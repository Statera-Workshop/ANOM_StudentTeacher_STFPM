# ANOM_StudentTeacher_STFPM (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `monitoring.anomaly_ood` |
| Learning paradigm (method) | weakly_supervised (teacher features as targets, registry 2) |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **fail**, seed repeats 4/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - AUROC below 0.6
- AUROC: **0.5935** (reference: 0.5)
- Training loss, first 10 % -> last 10 % of steps: 0.65311 -> 0.11165
- Re-check with 3x training steps: **pass** - AUROC = 0.8064 (reference 0.5)
- Re-check with 10x training steps: **pass** - AUROC = 0.8749 (reference 0.5)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | Crop36: Fashion classes normal, letters anomalous |
| Verdict | **fail** - AUROC below 0.6 |
| Metric | AUROC = **0.5935** (reference: chance / trivial baseline = 0.5) |
| Training loss, first 10 % → last 10 % | 0.65311 → 0.11165 |
| Compute | 0.029 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

STFPM (Wang et al. 2021): frozen ImageNet teacher, randomly initialised ResNet-18 student, loss = per-position squared distance of L2-normalised layer1-3 features; score = max of the summed maps; normal train 7433, test 6699 (4848 anomalies); steps 3000; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/ind_anom.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/ind_anom.py --model stfpm
python - <<'EOF'
import json; print(json.load(open("runs/ua_stfpm/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
