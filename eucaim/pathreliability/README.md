# PathReliability

A reliability audit and abstention gate for frozen image encoders in computational pathology.

| | |
|---|---|
| Provider | Instituto Ramón y Cajal de Investigación Sanitaria (IRYCIS), Madrid, Spain |
| Contact | Miguel-Angel Sicilia, msicilia@uah.es |
| Source | https://github.com/msicilia/pathreliability (tag `v0.3.0`) |
| Image | `harbor.eucaim.cancerimage.eu/processing-tools/pathreliability:0.3.0` (also `ghcr.io/msicilia/pathreliability:0.3.0`) |
| Licence | MIT |
| Tasks | one: `pathreliability-audit` |

## What it does

Pathology foundation models are usually used frozen, as feature extractors for a downstream
classifier, and are compared by that classifier's accuracy. Accuracy does not show whether a
model flags the inputs it should not classify. PathReliability embeds a labelled dataset with a
frozen encoder, fits a linear classifier on the embeddings and measures how that classifier
behaves beyond its accuracy:

- detection of inputs outside the classifier's classes (a held-out class, a second dataset,
  blurred patches), with four post-hoc scorers;
- calibration of the classifier's confidence;
- whether low confidence identifies the errors, so that abstaining helps;
- the accuracy lost under blur.

It also fits a two-threshold abstention gate: patches far from the training classes are
rejected, and patches whose prediction has low confidence are referred to a human. The encoder
is only asked to embed; it is not retrained. The method and its evaluation on thirteen encoders
and six public datasets are described in *A Reliability Audit and Abstention Gate for Frozen
Pathology Foundation Models* (Conelli, Sicilia, García-Barriocanal and Nogales; under review).

## Input

A dataset in the EUCAIM Common Data Model:

```
<dataset>/
├── clinical_mandatory_view.csv      one row per patient (patient_id, ...)
└── imaging_data/<patient_id>/<study>/<series>/*.dcm
```

or a materialised dataset described by `index.json`. Whole-slide images in DICOM (VL Whole Slide
Microscopy Image Storage) are read frame by frame at the resolution closest to `mpp` micrometres
per pixel (default 0.5); thumbnails, labels, overviews and background frames are skipped, and at
most `frames_per_series` frames (default 100) are taken from each series. Single-frame DICOM
images are read whole. The class of each patient is read from the clinical column `label_column`
(default `cancer_condition_histology_morphology`); whole patients are held out for testing.

The encoder is an adapter, a Python class in the image (`adapter`, `path/to/file.py:Class`). The
default, `/app/examples/toy_encoder.py:Colour`, is a numpy encoder for integration tests. A real
encoder is run from an image built `FROM` this one that adds its adapter and weights, so that no
network access is needed.

## Output

In the output directory: `report.html` and `report.json` (every measured value, beside the
ranges obtained in the method paper), `embeddings.npz`, and the gate (`gate.npz`, `gate.json`).
The outputs hold aggregate values and embeddings, no images.

## Execution

```bash
docker run --rm --user "$UID:$GID" --network none \
  -v /path/to/dataset:/data:ro -v /path/to/output:/output \
  harbor.eucaim.cancerimage.eu/processing-tools/pathreliability:0.3.0 \
  pathreliability audit --cdm /data --label-column cancer_condition_histology_morphology \
  --adapter /app/examples/toy_encoder.py:Colour --out /output
```

- Batch mode, no interaction, no state between runs; all paths and options on the command line.
- The image has no `ENTRYPOINT`; the command is given as `CMD`. It runs as an unprivileged user
  and with any UID and GID; it writes only to the output path, `/work` and `/tmp`. The input
  can be read-only.
- The log goes to standard error. SIGTERM and SIGINT stop a run with exit code 143 or 130.
- A health check passes while a run is in progress (heartbeat every 30 seconds).

## Requirements

- Processor: x86_64 or ARM64; no GPU.
- Memory: 4 GB at least; more for large encoders.
- Storage: about 400 MB to download the image, plus the data and the outputs.
- Network: none with an adapter whose weights are in the image. No incoming connections. The
  `--builtin` option, which downloads standard models, needs `huggingface.co:443` or
  `download.pytorch.org:443` and is not used on EUCAIM nodes.

## Contents

| Path | |
|---|---|
| `task_containers/pathreliability-audit/` | the Dockerfile of the image and how to build it |
| `metadata/FEM/` | FEM task, bundle and workflow |
| `metadata/cwl/` | standard CWL descriptors of the `audit` and `apply` commands (validated with `cwltool`) |
| `test/` | synthetic CDM dataset, expected outputs and the integration test |
