"""End-to-end smoke tests that run without any external data or network.

These verify that tensors flow through every component with the right shapes:
physics simulation -> rotation augmentation -> graph encoder -> contrastive loss,
plus zero-shot scoring and the fine-tuning head. Run with `pytest -q`.
"""

import torch

from IMUBFM.physics import PhysicsEngine, PhysicsConfig, RotationInvariantAugment
from IMUBFM.physics.rotation import random_rotation_matrices
from IMUBFM.data.skeleton import NUM_JOINTS, normalized_adjacency, location_to_joint_index
from IMUBFM.data.transforms import sample_joint_mask
from IMUBFM.models import IMUBFM, FineTuneModel
from IMUBFM.losses import clip_contrastive_loss
from IMUBFM.utils import evaluate_scores


def _fake_motion(T=30, V=NUM_JOINTS):
    positions = torch.randn(T, V, 3) * 0.1
    quats = torch.randn(T, V, 4)
    quats = quats / quats.norm(dim=-1, keepdim=True)
    return positions, quats


def test_rotation_matrices_are_orthonormal():
    R = random_rotation_matrices(16)
    eye = torch.eye(3).expand(16, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-4)
    dets = torch.linalg.det(R)
    assert torch.allclose(dets, torch.ones(16), atol=1e-4)


def test_physics_engine_shapes():
    pos, quat = _fake_motion()
    engine = PhysicsEngine(PhysicsConfig(noise_std=0.0))
    out = engine.simulate(pos, quat)
    assert out["acc"].shape == (30, NUM_JOINTS, 3)
    assert out["gyro"].shape == (30, NUM_JOINTS, 3)


def test_rotation_augment_preserves_shape():
    sig = torch.randn(4, 30, NUM_JOINTS, 3)
    aug = RotationInvariantAugment()
    out = aug(sig)
    assert out.shape == sig.shape


def test_adjacency_is_symmetric():
    A = normalized_adjacency()
    assert A.shape == (NUM_JOINTS, NUM_JOINTS)
    assert torch.allclose(A, A.t(), atol=1e-5)


def test_location_mapping():
    assert location_to_joint_index("wrist") >= 0
    assert location_to_joint_index("Right Wrist") >= 0
    assert location_to_joint_index("ankle") >= 0


def test_forward_and_contrastive_loss():
    model = IMUBFM(in_channels=6, embed_dim=64, text_kwargs={"backbone": None})
    signal = torch.randn(8, 6, 40, NUM_JOINTS)
    texts = [f"activity {i}" for i in range(8)]
    out = model(signal, texts)
    assert out["logits_per_signal"].shape == (8, 8)
    loss = clip_contrastive_loss(out["logits_per_signal"], out["logits_per_text"])
    assert torch.isfinite(loss)
    loss.backward()


def test_zero_shot_and_finetune_head():
    model = IMUBFM(in_channels=6, embed_dim=64, text_kwargs={"backbone": None})
    signal = torch.randn(5, 6, 40, NUM_JOINTS)
    prompts = ["walking", "sitting", "running"]
    scores = model.zero_shot(signal, prompts)
    assert scores.shape == (5, 3)

    metrics = evaluate_scores(scores, torch.randint(0, 3, (5,)), num_classes=3)
    assert set(metrics) == {"accuracy", "macro_f1", "r@2"}

    ft = FineTuneModel(model, num_classes=3, embed_dim=64)
    logits = ft(signal)
    assert logits.shape == (5, 3)


def test_joint_mask_range():
    for _ in range(20):
        m = sample_joint_mask(NUM_JOINTS, 1, 5)
        assert 1 <= int(m.sum().item()) <= 5
