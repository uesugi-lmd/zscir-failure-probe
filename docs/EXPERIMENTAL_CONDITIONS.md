# Experimental conditions (details not fully stated in the paper)

## Labels
- Failure: target rank `r > alpha * |G|` with alpha = 0.01 (gallery-relative, per query).
- Success: `r <= 10` (1-indexed, top 10).
- Intermediate queries (between the two cutoffs) are excluded from training and evaluation
  (12–57 % of queries depending on benchmark).
- Fashion-IQ: Dress / Shirt / Toptee are concatenated, but each query uses the gallery
  size of its own split.

## Target ranks
Cosine similarity between the composed query embedding and gallery image embeddings;
stable sort (ties keep gallery order); the reference image is excluded from the gallery
(official rule of each benchmark, e.g. CIRCO). CIRCO has multiple ground truths; the
primary target is used for the rank.

## Probe
- Input: `h_C`, the L2-normalised composed query embedding (the original loader
  normalises on load; the embeddings are unit-norm).
- Model: linear (logistic) classifier, zero-initialised.
- Optimiser: AdamW, lr 1e-2, weight decay 1e-2, 400 full-batch epochs, BCE-with-logits.
- Five probes per setting, each fit on a bootstrap resample of the training queries
  (resampling RNG: numpy `default_rng(12345)`); reported mean ± std over the five.
- AUROC is computed on the raw logits.
- Training data: the full training split (Table 1 caption). Label-free baselines are fit on a
  fixed 8,000-query subsample of the training split (drawn without replacement with
  numpy `default_rng(0)`, re-created for each encoder-benchmark cell).
- CIRCO: no training split, so the probe is trained on CIRR train and transferred. All
  pre-retrieval baselines (including IDF statistics) are likewise fit on CIRR train.
- Label-free scores: the sign (polarity) is chosen on the **training** set and applied
  unchanged to evaluation, to avoid using evaluation labels.

## Encoders
Five projection-based ZS-CIR encoders on the frozen CLIP ViT-L/14 backbone: Pic2Word,
SEARLE-XL, LinCIR, Context-I2W, FTI4CIR. Numbers in Table 1 are averaged over the five
encoders; the gray ± is the standard deviation across encoders.
(SEARLE's ViT-B/32 variant is excluded so that `h_C` and the text embedding share one space.)

## Evaluation metrics
- AUROC: the probability that a randomly chosen failure query receives a higher score than a
  randomly chosen success query. It is threshold-free and invariant to the failure rate, which
  differs strongly across benchmarks (about 20 % to 77 %), so values are comparable across
  columns. Scores are the raw probe logits (monotone in the predicted probability).
- AUPRC: average precision with failure as the positive class. It is reported alongside AUROC
  because it depends on the failure rate and therefore complements it.
- Both are computed only on the kept queries (success or failure; intermediate queries are
  excluded), with `sklearn.metrics.roc_auc_score` and `average_precision_score`.

## Hyperparameters
- Linear probe: fixed configuration (AdamW, lr 1e-2, weight decay 1e-2, 400 full-batch
  epochs, zero initialisation). The configuration is fixed rather than tuned per setting; there is
  no early stopping.
- MLP probe (supervised baseline): two hidden layers of 256 ReLU units, AdamW, up to 400
  epochs. The learning rate is selected from {1e-3, 3e-3, 1e-2} using a stratified 20 %
  inner-validation split; the same split is used for early stopping. Criterion: inner-validation
  AUROC.
- RND baseline: predictor and target are two-layer MLPs (512 ReLU hidden units, 256-d output),
  inputs standardised with training statistics; full-batch Adam, lr 1e-3, weight decay 1e-5,
  300 epochs.
- Label-free baselines: PCA with 64 components (reconstruction error), Mahalanobis distance
  after a 50-component PCA with Ledoit-Wolf covariance, PCA-KMeans with 32 clusters.

## Compute
One NVIDIA GeForce RTX 4090 (24 GB), Intel Xeon Silver 4310, 62 GiB RAM, Ubuntu 24.04 LTS
(Linux 6.14), Python 3.12, PyTorch 2.5.1 (CUDA 12.1), scikit-learn 1.8.

## Statistics
- Intervals in the paper (e.g. the probe minus the best label-free baseline, +.096
  [.076, .118]) come from a **cell-clustered percentile bootstrap**: the 20
  encoder x benchmark cells are resampled, 10,000 replicates. Queries are not resampled.

## Not covered here
Table 1 baselines, the transfer analyses, the textual-surface-feature control (Sec. 4.3),
and the alternative-label analyses (Sec. 4.2).
