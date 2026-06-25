"""SMPL 22-joint skeleton (Appendix A.1) and its graph structure.

HumanML3D motions follow the SMPL body skeleton restricted to 22 joints (the
two hand joints of the 24-joint SMPL body are dropped). The kinematic tree below
defines the spatial edges of the graph encoder, and the joint name table is used
to map a real device location (e.g. "wrist", "ankle") onto its nearest skeleton
joint at inference / fine-tuning time (Section 3.3.3, Fig. 3).
"""

from __future__ import annotations

import torch

# index -> joint name (SMPL ordering, 22 joints)
SMPL_JOINT_NAMES: list[str] = [
    "pelvis",          # 0  (root)
    "left_hip",        # 1
    "right_hip",       # 2
    "spine1",          # 3
    "left_knee",       # 4
    "right_knee",      # 5
    "spine2",          # 6
    "left_ankle",      # 7
    "right_ankle",     # 8
    "spine3",          # 9
    "left_foot",       # 10
    "right_foot",      # 11
    "neck",            # 12
    "left_collar",     # 13
    "right_collar",    # 14
    "head",            # 15
    "left_shoulder",   # 16
    "right_shoulder",  # 17
    "left_elbow",      # 18
    "right_elbow",     # 19
    "left_wrist",      # 20
    "right_wrist",     # 21
]

# parent index for each joint; the root points to itself.
SMPL_PARENTS: list[int] = [
    0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
]

NUM_JOINTS = len(SMPL_JOINT_NAMES)

# Coarse mapping from common wearable-device location strings to the nearest
# skeleton joint. Used to assign real signals onto the graph.
LOCATION_TO_JOINT: dict[str, str] = {
    "head": "head",
    "neck": "neck",
    "chest": "spine3",
    "back": "spine2",
    "lower_back": "spine1",
    "waist": "pelvis",
    "hip": "pelvis",
    "torso": "spine2",
    "upper_arm": "right_shoulder",
    "arm": "right_elbow",
    "forearm": "right_elbow",
    "right_wrist": "right_wrist",
    "left_wrist": "left_wrist",
    "wrist": "right_wrist",
    "hand": "right_wrist",
    "thigh": "right_hip",
    "upper_leg": "right_hip",
    "leg": "right_knee",
    "knee": "right_knee",
    "shin": "right_knee",
    "ankle": "right_ankle",
    "foot": "right_foot",
    "pocket": "right_hip",
}


def joint_index(name: str) -> int:
    """Return the skeleton joint index for a joint name."""
    return SMPL_JOINT_NAMES.index(name)


def location_to_joint_index(location: str) -> int:
    """Map a free-form device location string to the nearest joint index."""
    key = location.strip().lower().replace(" ", "_").replace("-", "_")
    if key in LOCATION_TO_JOINT:
        return joint_index(LOCATION_TO_JOINT[key])
    # fall back to a substring match before giving up
    for loc, joint in LOCATION_TO_JOINT.items():
        if loc in key or key in loc:
            return joint_index(joint)
    raise KeyError(f"unknown device location: {location!r}")


def adjacency_matrix(self_loops: bool = True) -> torch.Tensor:
    """Symmetric binary adjacency ``A`` of shape ``(V, V)`` from the tree."""
    V = NUM_JOINTS
    A = torch.zeros(V, V)
    for child, parent in enumerate(SMPL_PARENTS):
        if child == parent:
            continue
        A[child, parent] = 1.0
        A[parent, child] = 1.0
    if self_loops:
        A += torch.eye(V)
    return A


def normalized_adjacency(alpha: float = 1e-3) -> torch.Tensor:
    """Symmetric normalization ``Λ^{-1/2} A Λ^{-1/2}`` used by the ST-GCN.

    ``Λ_ii = Σ_l A_il + alpha`` with a small ``alpha`` to avoid empty rows
    (matching the convention in Eq. 9, with alpha = 0.001).
    """
    A = adjacency_matrix(self_loops=True)
    deg = A.sum(dim=1) + alpha
    d_inv_sqrt = torch.diag(deg.pow(-0.5))
    return d_inv_sqrt @ A @ d_inv_sqrt
