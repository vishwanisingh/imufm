"""Load the processed xdash pickles into a flat record list.

Each pickle is a dict {subject_id: ndarray (T, C_raw)} where column 0 is a
timestamp (seconds) and the remaining columns are sensor channels. Group
(control/patient) and task (1..6) come from the filename.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Record:
    subject: str            # e.g. "fx01" (control) or "PX17" (patient)
    group: int              # 0 = control, 1 = patient
    group_name: str         # "control" / "patient"
    task: int               # 1..6
    time: np.ndarray        # (T,) timestamps in seconds
    signals: np.ndarray     # (T, C) selected channels (time col removed)
    meta: dict = field(default_factory=dict)


def _select_channels(arr: np.ndarray, time_col: int, channel_indices):
    """Return (time, signals) given the raw (T, C_raw) array."""
    arr = np.asarray(arr, dtype=np.float64)
    time = arr[:, time_col]
    if channel_indices is None:
        keep = [c for c in range(arr.shape[1]) if c != time_col]
    else:
        keep = [c for c in channel_indices if c != time_col]
    return time, arr[:, keep]


def load_records(cfg: dict) -> list[Record]:
    """Load every (group, task) pickle into a list of Record objects."""
    d = cfg["data"]
    s = cfg["signal"]
    processed_dir = d["processed_dir"]
    time_col = s["time_col"]
    channel_indices = s.get("channel_indices")
    accel_channels = set(s.get("accel_channels") or [])
    convert = s.get("convert_g_to_ms2", False)

    records: list[Record] = []
    for group_name, group_label in d["groups"].items():
        for task in d["tasks"]:
            path = os.path.join(processed_dir, f"{group_name}_data_task{task}.pkl")
            if not os.path.exists(path):
                print(f"[load] missing (skipped): {path}")
                continue
            with open(path, "rb") as fh:
                table = pickle.load(fh)
            for subject, raw in table.items():
                time, sig = _select_channels(raw, time_col, channel_indices)
                if convert and accel_channels:
                    # accel_channels are indices into the RAW array; remap to
                    # positions within the kept channel block.
                    kept = (channel_indices
                            or [c for c in range(np.asarray(raw).shape[1]) if c != time_col])
                    for rawc in accel_channels:
                        if rawc in kept:
                            sig[:, kept.index(rawc)] *= 9.80665 #TODO:
                records.append(Record(
                    subject=str(subject),
                    group=int(group_label),
                    group_name=group_name,
                    task=int(task),
                    time=time,
                    signals=sig,
                ))
    if not records:
        raise FileNotFoundError(f"No pickles found under {processed_dir!r}")

    n_sub = len({r.subject for r in records})
    print(f"[load] {len(records)} records | {n_sub} unique subjects | "
          f"channels={records[0].signals.shape[1]}")
    return records