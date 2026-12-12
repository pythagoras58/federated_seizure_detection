"""CHB-MIT summary parsing and EDF loading.

Protocol decisions (docs/01_dataset_feasibility.md):
- chb21 is the same patient as chb01 -> patient unit "P01".
- chb24 has no subject info -> excluded from the main analysis.
- 18 bipolar channels common to the standard montage; files missing any are dropped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyedflib

CHANNELS_18 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",      # left temporal chain
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",      # left parasagittal chain
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",      # right parasagittal chain
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",      # right temporal chain
    "FZ-CZ", "CZ-PZ",                         # midline chain
]
# Index ranges of longitudinal chains, used for neighbour correlation in the SQI.
CHAINS = [range(0, 4), range(4, 8), range(8, 12), range(12, 16), range(16, 18)]

EXCLUDED_CASES = {"chb24"}
CASE_TO_PATIENT = {f"chb{i:02d}": f"P{i:02d}" for i in range(1, 24)}
CASE_TO_PATIENT["chb21"] = "P01"

_FILE_RE = re.compile(r"File Name:\s*(\S+\.edf)", re.I)
_START_RE = re.compile(r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", re.I)
_END_RE = re.compile(r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", re.I)


@dataclass
class FileInfo:
    case: str
    name: str
    seizures: list[tuple[int, int]] = field(default_factory=list)  # (start_s, end_s)

    @property
    def patient(self) -> str:
        return CASE_TO_PATIENT[self.case]


def parse_summary(path: Path) -> dict[str, FileInfo]:
    """Return {edf_name: FileInfo} for one chbNN-summary.txt."""
    case = path.name.split("-")[0]
    out: dict[str, FileInfo] = {}
    cur: FileInfo | None = None
    pending_start: int | None = None
    for line in path.read_text(errors="replace").splitlines():
        if m := _FILE_RE.search(line):
            cur = FileInfo(case, m.group(1))
            out[cur.name] = cur
            pending_start = None
        elif cur is not None and (m := _START_RE.search(line)):
            pending_start = int(m.group(1))
        elif cur is not None and (m := _END_RE.search(line)):
            if pending_start is None:
                raise ValueError(f"{path}: end time without start for {cur.name}")
            cur.seizures.append((pending_start, int(m.group(1))))
            pending_start = None
    return out


def list_files(root: Path) -> list[FileInfo]:
    """All EDF files of included cases, with seizure annotations from the summaries.

    Files listed in RECORDS but absent from a summary (no seizure info) are
    treated as seizure-free, as the summaries list every seizure file.
    """
    records = [r.strip() for r in (root / "RECORDS").read_text().splitlines() if r.strip()]
    summaries: dict[str, dict[str, FileInfo]] = {}
    files = []
    for rel in records:
        case, name = rel.split("/")
        if case in EXCLUDED_CASES:
            continue
        if case not in summaries:
            summaries[case] = parse_summary(root / case / f"{case}-summary.txt")
        files.append(summaries[case].get(name, FileInfo(case, name)))
    return files


def load_edf_18(path: Path) -> tuple[np.ndarray, float, np.ndarray, np.ndarray] | str:
    """Load the 18 standard channels in microvolts.

    Returns (data[18, T], fs, phys_min[18], phys_max[18]) or a string reason
    if the file cannot be used. Duplicate labels (e.g. T8-P8) -> first occurrence.
    """
    with pyedflib.EdfReader(str(path)) as f:
        labels = [lab.strip().upper() for lab in f.getSignalLabels()]
        if not all(ch in labels for ch in CHANNELS_18):
            return _load_referential(f, labels)
        idx = [labels.index(ch) for ch in CHANNELS_18]
        fs = {f.getSampleFrequency(i) for i in idx}
        if len(fs) != 1:
            return f"mixed sampling rates {fs}"
        data = np.stack([f.readSignal(i) for i in idx]).astype(np.float32)
        pmin = np.array([f.getPhysicalMinimum(i) for i in idx], dtype=np.float32)
        pmax = np.array([f.getPhysicalMaximum(i) for i in idx], dtype=np.float32)
    return data, float(fs.pop()), pmin, pmax


def _load_referential(f, labels: list[str]):
    """Files recorded against a common reference (chb12_27-29: 'F7-CS2' or bare 'F7',
    with 'O1' mislabelled '01'): derive each bipolar channel A-B = (A-ref) - (B-ref).
    Physical limits of a derived channel are the difference range; clipping of the
    individual referential inputs is therefore not detected for these files."""
    ref = {}
    for i, lab in enumerate(labels):
        e = lab.removesuffix("-CS2")
        e = "O1" if e == "01" else e
        if e and "-" not in e and e not in ref:
            ref[e] = i
    pairs = [ch.split("-") for ch in CHANNELS_18]
    for a, b in pairs:
        for e in (a, b):
            if e not in ref:
                return f"missing channel {a}-{b} (no bipolar or referential {e})"
    used = sorted({ref[e] for p in pairs for e in p})
    fs = {f.getSampleFrequency(i) for i in used}
    if len(fs) != 1:
        return f"mixed sampling rates {fs}"
    sig = {i: f.readSignal(i).astype(np.float32) for i in used}
    data = np.stack([sig[ref[a]] - sig[ref[b]] for a, b in pairs])
    pmin = np.array([f.getPhysicalMinimum(ref[a]) - f.getPhysicalMaximum(ref[b]) for a, b in pairs], np.float32)
    pmax = np.array([f.getPhysicalMaximum(ref[a]) - f.getPhysicalMinimum(ref[b]) for a, b in pairs], np.float32)
    return data, float(fs.pop()), pmin, pmax
