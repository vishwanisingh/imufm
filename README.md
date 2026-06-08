# IMUBFM — Unified Pre-training for Motion Time Series

IMUBFM is a pre-trained model for motion (IMU) time series that
generalizes across three things existing methods struggle with: **device location**,
**device mounting orientation**, and **activity type**. # TODO: add all

The core idea: there is no large labeled IMU corpus, but there *is* a large corpus of
text-described human motion *skeletons* (HumanML3D). So IMUBFM

1. **simulates** IMU signals (acceleration, angular velocity) from skeleton motion with a
   physics engine,
2. makes them **rotation-invariant** via random SO(3) augmentation,
3. encodes them with a **spatio-temporal graph network** over the body skeleton, and
4. **contrastively aligns** them with LLM-augmented text descriptions (CLIP-style), #TODO: non-contrastive approaches too

then transfers to real benchmarks zero-shot, few-shot, or full-shot.


## Install

```bash
pip install -e ".[clip,dev]"
```

`torch` and `numpy` are the only hard requirements. `open_clip_torch` powers the text
encoder; without it you can still run everything with a fallback bag-of-tokens encoder
(`--no-clip`) for plumbing/tests.

## Layout

```
IMUBFM/
  physics/
    quaternion.py     Hamilton-convention quaternion algebra + finite differences
    simulator.py      Physics engine: positions/orientations -> acc/gyro
    rotation.py       Uniform SO(3) sampling + rotation-invariant augment
  data/
    skeleton.py       SMPL 22-joint tree, graph adjacency, location->joint map
    transforms.py     resample (20 Hz), normalize, joint masking, graph assembly
    humanml3d.py      Pre-training dataset (simulates IMU on the fly)
    downstream.py     Real-world HAR benchmark wrapper
  models/
    layers.py         Spatial graph conv + temporal conv ST-GCN block
    graph_encoder.py  Stacked ST-GCN + graph average pooling
    text_encoder.py   CLIP text tower wrapper
    imufm.py          Dual-encoder model, contrastive logits, zero-shot, finetune head
  losses/
    contrastive.py    Symmetric InfoNCE
  augment/
    text_augment.py   GPT-3.5 paraphrase template + offline cache
  engine/
    pretrain.py       Contrastive pre-training loop
    inference.py      Zero-shot evaluation
    finetune.py       Few-/full-shot fine-tuning
  utils/
    metrics.py        accuracy, macro-F1, R@2
    misc.py           seeding, device, checkpoint I/O
config/                default.py + pretrain.yaml
scripts/               pretrain.py, zero_shot_eval.py, finetune.py
tests/                 test_smoke.py (no data/network needed)
```

## How the pieces map to the method

**Physics engine** For each skeleton joint we have a global position
`p(t)` and a local→global orientation quaternion `q(t)`. IMUs measure body-frame
specific force and angular velocity, recovered as

```
v(t) = q*(t) ⊗ p'(t)  ⊗ q(t)
a(t) = q*(t) ⊗ p''(t) ⊗ q(t)
ω(t) = 2 q*(t) ⊗ q'(t)
x̃(t) = x(t) + n(t),  n ~ N(0, σ)
```

Derivatives use central finite differences; a gravity term is optionally subtracted so
`acc` behaves like a real accelerometer (specific force).

**Rotation-invariant augmentation** Every iteration draws one Haar-uniform
`R ~ SO(3)` *per joint* (subgroup/Arvo algorithm) and applies it to that joint's signal,
so the encoder never overfits to a particular mounting orientation or SDK axis convention.

**Graph encoder** The 22 SMPL joints form a graph; spatial graph
convolutions mix neighbours via the normalized adjacency `Λ^{-1/2} A Λ^{-1/2}` (with
`α = 1e-3` to avoid empty rows), followed by temporal convolutions and graph average
pooling. Random joint masking (1–5 active joints) during pre-training emulates sparse
real-world device coverage and matches the zero-fill used at inference.

**Text encoder + augmentation** Descriptions are encoded with the CLIP
text tower (pretrained init). An LLM paraphrases each description (`k=3`); paraphrases
are best precomputed offline into a JSON cache (`augment.precompute_paraphrases`).

**Contrastive learning** Standard symmetric CLIP InfoNCE over a batch,
with a learnable temperature initialized from CLIP.

**Transfer**
- *Zero-shot*: assign real signals to their nearest skeleton joint, encode label names as
  prompts, predict the highest-similarity label.
- *Fine-tune*: drop the text encoder, keep the graph encoder, add a linear classifier,
  train with cross-entropy. Few-shot subsamples K windows/class; full-shot uses all.

## Quickstart

```bash
# 1. Pre-train on simulated HumanML3D (see data/humanml3d.py for the expected layout)
python scripts/pretrain.py --root data/humanml3d --epochs 50 --batch-size 64

# 2. Zero-shot eval on a prepared benchmark
python scripts/zero_shot_eval.py --ckpt checkpoints/IMUBFM_pretrained.pt \
    --benchmark data/pamap2.pt

# 3. Few-shot fine-tune (5 samples/class)
python scripts/finetune.py --ckpt checkpoints/IMUBFM_pretrained.pt \
    --train data/pamap2_train.pt --test data/pamap2_test.pt --shots 5
```

## Preparing data

This repo does **not** redistribute datasets. You provide:

- **HumanML3D** as `data/humanml3d/index.json` + `data/humanml3d/motions/<id>.npz`
  (`positions` `(T,V,3)`, `orientations` `(T,V,4)`). Override
  `HumanML3DDataset.load_sequence` for other formats. If your source gives SMPL pose
  parameters rather than per-joint global positions/quaternions, run them through SMPL
  forward kinematics first to obtain those arrays.
- **Downstream benchmarks** as a torch blob `{"windows", "label_names", "src_hz"}`, where
  each window is `{"signals": {location: (T,C) tensor}, "label": int}`. The
  `location` strings are mapped to skeleton joints by `data/skeleton.py`.

## Tests

```bash
pytest -q
```

The smoke tests run the entire forward path on random tensors (no data, no network) and
check that rotations are valid SO(3), the physics engine produces correct shapes, and the
contrastive / zero-shot / fine-tune paths are differentiable and well-shaped.

