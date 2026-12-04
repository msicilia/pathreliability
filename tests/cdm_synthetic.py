"""
cdm_synthetic.py
================
Small synthetic datasets in the EUCAIM Common Data Model, for the tests and for the
integration test of the EUCAIM submission. No real data.

Each patient has one study with one series, a whole-slide image in DICOM (VL Whole
Slide Microscopy Image Storage, JPEG baseline frames): a full-resolution instance of
`tiles` x `tiles` frames at 0.5 micrometres per pixel, of which the first row is
background, a half-resolution instance and a thumbnail. The colour of the tissue
depends on the patient's class, which is written to the clinical table in the column
`LABEL_COLUMN`.
"""
from __future__ import annotations

import csv
import io
import os

import numpy as np
from PIL import Image

LABEL_COLUMN = "cancer_condition_histology_morphology"
CLASSES = {"CLIN1000061": (200, 110, 160), "CLIN1000062": (150, 100, 190),
           "CLIN1000063": (190, 150, 120)}
WSI_SOP_CLASS = "1.2.840.10008.5.1.4.1.1.77.1.6"
CLINICAL_COLUMNS = ("patient_id", "dataset_id", "patient_birth_sex",
                    "cancer_condition_age_at_diagnosis", LABEL_COLUMN)


def _jpeg(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def _tile(colour, rng, size: int, background: bool) -> np.ndarray:
    if background:
        return np.clip(242 + rng.normal(0, 3, (size, size, 3)), 0, 255).astype(np.uint8)
    base = np.array(colour, float) + rng.normal(0, 12, 3)
    texture = rng.normal(0, 25, (size, size, 3))
    return np.clip(base + texture, 0, 255).astype(np.uint8)


def write_wsi(path: str, tiles: list[np.ndarray], columns: int, mpp: float,
              image_type: str, uids: dict) -> None:
    """One instance of a whole-slide image whose frames are `tiles`, row by row."""
    from pydicom.dataset import FileMetaDataset
    from pydicom.encaps import encapsulate
    from pydicom.sequence import Sequence
    from pydicom.uid import JPEGBaseline8Bit, generate_uid
    from pydicom import Dataset

    size = tiles[0].shape[0]
    rows = -(-len(tiles) // columns)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = WSI_SOP_CLASS
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = JPEGBaseline8Bit
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = WSI_SOP_CLASS, meta.MediaStorageSOPInstanceUID
    ds.PatientID, ds.StudyInstanceUID = uids["patient"], uids["study"]
    ds.SeriesInstanceUID, ds.FrameOfReferenceUID = uids["series"], uids["frame"]
    ds.Modality = "SM"
    ds.ImageType = ["DERIVED", "PRIMARY", image_type, "NONE"]
    ds.Rows = ds.Columns = size
    ds.NumberOfFrames = len(tiles)
    ds.TotalPixelMatrixColumns, ds.TotalPixelMatrixRows = columns * size, rows * size
    ds.DimensionOrganizationType = "TILED_FULL"
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 3, "YBR_FULL"
    ds.PlanarConfiguration = 0
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.LossyImageCompression = "01"
    measures = Dataset()
    measures.PixelSpacing = [mpp / 1000.0, mpp / 1000.0]
    shared = Dataset()
    shared.PixelMeasuresSequence = Sequence([measures])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])
    ds.PixelData = encapsulate([_jpeg(t) for t in tiles])
    ds["PixelData"].VR = "OB"
    ds.save_as(path, enforce_file_format=True)


def make_cdm(root: str, patients_per_class: int = 6, tiles: int = 4, size: int = 64,
             seed: int = 0, dataset_id: str = "synthetic-1", classes=None) -> str:
    """Write a CDM dataset under `root`; return the path of its clinical table."""
    from pydicom.uid import generate_uid

    classes = classes or CLASSES
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    rows = []
    for k, (label, colour) in enumerate(classes.items()):
        for i in range(patients_per_class):
            patient = f"{dataset_id}-p{k}{i:02d}"
            uids = dict(patient=patient, study=generate_uid(), series=generate_uid(),
                        frame=generate_uid())
            series_dir = os.path.join(root, "imaging_data", patient, "study-1", "series-1")
            os.makedirs(series_dir, exist_ok=True)
            full = [_tile(colour, rng, size, background=r == 0)
                    for r in range(tiles) for _ in range(tiles)]
            write_wsi(os.path.join(series_dir, "level-0.dcm"), full, tiles, 0.5, "VOLUME", uids)
            half = [np.asarray(Image.fromarray(t).resize((size // 2, size // 2))) for t in full]
            merged = [np.concatenate([np.concatenate(half[r * tiles + c: r * tiles + c + 2], 1),
                                      np.concatenate(half[(r + 1) * tiles + c:
                                                          (r + 1) * tiles + c + 2], 1)], 0)
                      for r in range(0, tiles, 2) for c in range(0, tiles, 2)]
            write_wsi(os.path.join(series_dir, "level-1.dcm"), merged, tiles // 2, 1.0,
                      "VOLUME", uids)
            thumb = [np.asarray(Image.fromarray(merged[0]).resize((size, size)))]
            write_wsi(os.path.join(series_dir, "thumbnail.dcm"), thumb, 1, 4.0, "THUMBNAIL",
                      uids)
            rows.append(dict(patient_id=patient, dataset_id=dataset_id,
                             patient_birth_sex="COM1001366",
                             cancer_condition_age_at_diagnosis=int(rng.integers(40, 85)),
                             **{LABEL_COLUMN: label}))
    table = os.path.join(root, "clinical_mandatory_view.csv")
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CLINICAL_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return table
