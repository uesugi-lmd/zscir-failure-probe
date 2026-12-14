# Can We Predict Failure Before Retrieval?

Code accompanying *"Can We Predict Failure Before Retrieval? Diagnosing Failure
Signals in Zero-Shot Composed Image Retrieval"* (AAAI 2027).

## Abstract
Composed image retrieval (CIR) retrieves a target image by combining a reference image with a textual modification. Zero-shot CIR (ZS-CIR) performs this task without task-specific supervision, but often suffers from catastrophic retrieval failures in which the target image is ranked too low to be recovered by downstream re-ranking. We investigate whether such failures are already predictable before retrieval. Specifically, we present the first evidence that catastrophic retrieval failures are predictable before gallery access in ZS-CIR. From frozen query representations, a simple linear probe trained on past retrieval outcomes achieves a mean AUROC of 0.767, exceeding all label-free pre-retrieval predictors. This result suggests that retrieval performance is partially determined by the query representation itself. We then analyze this pre-retrieval failure signal from three complementary perspectives: modality, benchmark, and model. First, it is concentrated in the modification-text and composed representations, while the reference image contributes little. Second, it transfers across unseen benchmarks by capturing text-related query difficulty, whereas failures requiring image-text composition remain benchmark-specific. Third, it generalizes across independently trained ZS-CIR encoders, suggesting a shared notion of query difficulty rather than encoder-specific failure patterns. These findings show that frozen query representations already contain diagnostic information about retrieval quality before gallery access, providing a new perspective on the representations learned by ZS-CIR models.

This repository contains the core pieces needed to re-run the failure probe: label
definition, target-rank computation, the linear probe, and the metrics.

## Layout
```
failure_probe/labels.py      failure / success labels (alpha = 0.01, success r <= 10)
failure_probe/probe.py       linear probe on h_C (AdamW, BCE, 5 bootstrap probes)
failure_probe/metrics.py     AUROC / AUPRC, bootstrap CI
scripts/compute_target_ranks.py   0-indexed target rank, cosine, stable sort, reference excluded
scripts/train_eval_probe.py       train on a train split, evaluate on val
docs/EXPERIMENTAL_CONDITIONS.md   conditions not fully described in the paper  <-- read this
```

## Quick start
```bash
pip install -r requirements.txt
python scripts/train_eval_probe.py --demo        # synthetic smoke test (no data needed)
```
With real data, produce `hC` (query-side composed embedding of a ZS-CIR encoder) with the
encoder's official code, compute ranks with `compute_target_ranks.py`, then:
```bash
python scripts/train_eval_probe.py --train cirr_train.npz --eval cirr_val.npz
```
(`.npz` fields are documented in each script's docstring.) For CIRCO, which has no
training split, train on CIRR and evaluate on CIRCO.

## Computing resources
- GPU: NVIDIA GeForce RTX 4090 (24 GB)
- CPU: Intel Xeon Silver 4310
- Memory: 62 GiB
- OS: Ubuntu 24.04 LTS (Linux 6.14)
- Python 3.12
- PyTorch 2.5.1 (CUDA 12.1)
- scikit-learn 1.8
