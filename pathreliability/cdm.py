"""
cdm.py
======
Patch sets stored in the EUCAIM Common Data Model (CDM).

A CDM dataset directory holds the clinical table `clinical_mandatory_view.csv`, one
row per patient with the column `patient_id`, and the images as DICOM files under

    imaging_data/<patient_id>/<study>/<series>/*.dcm

A materialised dataset that has an `index.json` file instead (a list of studies, each
with `subjectName` and `path`) is read through that file, with `subjectName` as the
patient id.

A whole-slide image in DICOM (VL Whole Slide Microscopy Image) stores its pixels as
tiles, one frame per tile, in one instance per resolution. The frames of one
resolution are the patches: the instance whose pixel spacing is closest to `mpp`
micrometres per pixel, or the largest one when the spacing is not recorded. Thumbnail,
label and overview images are skipped. Frames that are mostly background are skipped,
and at most `frames_per_series` frames are taken from each series. A single-frame
DICOM image is one patch.

A patch is referred to as `<file>::<frame>`. Labels come from one column of the
clinical table and apply to all patches of a patient, so they are patient- or
slide-level labels, and the patient is the group id of each patch.
"""
from __future__ import annotations

import csv
import json
import logging
import os

import numpy as np

log = logging.getLogger("pathreliability")

CLINICAL_TABLE = "clinical_mandatory_view.csv"
IMAGING_DIR = "imaging_data"
INDEX_FILE = "index.json"
PATIENT_COLUMN = "patient_id"
SEPARATOR = "::"
MPP = 0.5                       # target resolution, micrometres per pixel
FRAMES_PER_SERIES = 100
TISSUE_FRACTION = 0.35          # a frame is kept when this share of its pixels is tissue
MAX_TRIES = 10                  # frames examined per frame kept, at most
SKIPPED_TYPES = {"THUMBNAIL", "LABEL", "OVERVIEW"}


def is_frame(ref: str) -> bool:
    return SEPARATOR in ref


def frame_ref(path: str, index: int) -> str:
    return f"{path}{SEPARATOR}{index}"


def read_frame(ref: str) -> np.ndarray:
    """Pixels of one patch `<file>::<frame>` as uint8 [H, W, 3]."""
    from pydicom.pixels import pixel_array
    path, index = ref.rsplit(SEPARATOR, 1)
    return _rgb(pixel_array(path, index=int(index)))


def _rgb(a: np.ndarray) -> np.ndarray:
    if a.dtype != np.uint8:
        a = a.astype(np.float64)
        span = a.max() - a.min()
        a = ((a - a.min()) / span * 255.0 if span else np.zeros_like(a)).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    return a[:, :, :3]


def tissue_fraction(rgb: np.ndarray) -> float:
    """Share of pixels that are tissue: coloured (max - min channel > 20) and not white."""
    rgb = rgb.astype(np.int16)
    coloured = rgb.max(axis=2) - rgb.min(axis=2) > 20
    return float((coloured & (rgb.mean(axis=2) < 230)).mean())


def _series(root: str) -> list[tuple[str, str]]:
    """(patient id, series directory) of each series of the dataset."""
    index = os.path.join(root, INDEX_FILE)
    if os.path.exists(index):
        with open(index) as f:
            studies = json.load(f)
        out = []
        for study in studies:
            base = os.path.join(root, study["path"])
            for s in study.get("series") or [{"folderName": ""}]:
                out.append((str(study["subjectName"]), os.path.join(base, s["folderName"])))
        return out
    imaging = os.path.join(root, IMAGING_DIR)
    if not os.path.isdir(imaging):
        raise NotADirectoryError(f"{root}: no {IMAGING_DIR}/ directory and no {INDEX_FILE}")
    out = []
    for patient in sorted(os.listdir(imaging)):
        for r, dirs, files in sorted(os.walk(os.path.join(imaging, patient))):
            dirs.sort()
            if any(not f.startswith(".") for f in files):
                out.append((patient, r))
    return out


def _header(path: str):
    import pydicom
    try:
        return pydicom.dcmread(path, stop_before_pixels=True)
    except Exception:                              # not a DICOM file
        return None


def _mpp(ds) -> float | None:
    try:
        spacing = ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing
        return float(spacing[0]) * 1000.0
    except (AttributeError, IndexError, KeyError, TypeError):
        return None


def _instances(series_dir: str, mpp: float) -> list[tuple[str, int]]:
    """(file, number of frames) of the instances whose frames are patches."""
    found = []
    for f in sorted(os.listdir(series_dir)):
        path = os.path.join(series_dir, f)
        if not os.path.isfile(path) or f.startswith("."):
            continue
        ds = _header(path)
        if ds is None or "Rows" not in ds:          # no image (e.g. a structured report)
            continue
        kinds = {str(v).upper() for v in getattr(ds, "ImageType", [])}
        if kinds & SKIPPED_TYPES:
            continue
        found.append((path, int(getattr(ds, "NumberOfFrames", 1) or 1),
                      int(getattr(ds, "TotalPixelMatrixColumns", 0) or 0), _mpp(ds)))
    levels = [x for x in found if x[2]]          # resolutions of a whole-slide image
    if len(levels) > 1:
        spaced = [x for x in levels if x[3]]
        best = (min(spaced, key=lambda x: abs(np.log(x[3] / mpp))) if spaced
                else max(levels, key=lambda x: x[2]))
        found = [x for x in found if not x[2]] + [best]
    return [(path, n) for path, n, _, _ in found]


def _frames(series_dir: str, mpp: float, limit: int, rng) -> list[str]:
    """Patch references of one series: tissue frames, at most `limit`."""
    refs = []
    for path, n in _instances(series_dir, mpp):
        if n == 1:
            refs.append(frame_ref(path, 0))
            continue
        kept = []
        for tries, i in enumerate(rng.permutation(n)):
            if len(kept) >= limit or tries >= MAX_TRIES * limit:
                break
            ref = frame_ref(path, int(i))
            if tissue_fraction(read_frame(ref)) >= TISSUE_FRACTION:
                kept.append(ref)
        refs += sorted(kept, key=lambda r: int(r.rsplit(SEPARATOR, 1)[1]))
    return refs[:limit] if limit else refs


def read_labels(table: str, column: str) -> dict[str, str]:
    """patient id -> label, from one column of a clinical table."""
    with open(table, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{table}: empty table")
    for c in (PATIENT_COLUMN, column):
        if c not in rows[0]:
            raise ValueError(f"{table}: no column {c!r}; columns are {', '.join(rows[0])}")
    return {r[PATIENT_COLUMN]: r[column].strip() for r in rows if r[column].strip()}


def list_cdm(root: str, label_column: str | None = None, label_table: str | None = None,
             mpp: float = MPP, frames_per_series: int = FRAMES_PER_SERIES, seed: int = 0):
    """Patches of a CDM dataset: (references, labels, class names, patient ids).

    Without `label_column` the patches are unlabelled and labels and class names are
    None. Patients without a value in the label column are left out.
    """
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")
    labels_of = None
    if label_column:
        labels_of = read_labels(label_table or os.path.join(root, CLINICAL_TABLE), label_column)
    rng = np.random.default_rng(seed)
    refs, patients, unlabelled = [], [], set()
    for patient, series_dir in _series(root):
        if labels_of is not None and patient not in labels_of:
            unlabelled.add(patient)
            continue
        found = _frames(series_dir, mpp, frames_per_series, rng)
        refs += found
        patients += [patient] * len(found)
    if unlabelled:
        log.info("%d patients without a value in %s are left out", len(unlabelled), label_column)
    if not refs:
        raise ValueError(f"{root}: no DICOM patches found")
    refs, patients = np.array(refs), np.array(patients)
    log.info("CDM dataset %s: %d patches from %d patients", root, len(refs),
             len(np.unique(patients)))
    if labels_of is None:
        return refs, None, None, patients
    classes = sorted({labels_of[p] for p in patients})
    if len(classes) < 2:
        raise ValueError(f"{label_column}: the patients found have fewer than two labels")
    labels = np.array([classes.index(labels_of[p]) for p in patients])
    log.info("labels from %s (patient level): %s", label_column,
             ", ".join(f"{c} {int((labels == k).sum())}" for k, c in enumerate(classes)))
    return refs, labels, classes, patients
