cwlVersion: v1.2
class: CommandLineTool
id: pathreliability-audit
label: PathReliability audit
doc: |
  Reliability audit of a frozen image encoder: embeds a labelled patch set with the
  encoder, fits a linear probe on the embeddings and reports out-of-distribution
  detection, calibration, selective prediction and the effect of blur, and fits a
  two-threshold abstention gate. The patch set is a dataset in the EUCAIM Common Data
  Model (cdm, labelled from a column of its clinical table) or a directory with one
  subdirectory per class (data). The encoder is given by an adapter file or by a
  standard model name (builtin, which downloads weights and needs network access).

requirements:
  InlineJavascriptRequirement: {}
hints:
  DockerRequirement:
    dockerPull: ghcr.io/msicilia/pathreliability:0.3.0
  ResourceRequirement:
    coresMin: 2
    ramMin: 4096
  SoftwareRequirement:
    packages:
      pathreliability:
        version: ["0.3.0"]

baseCommand: [pathreliability, audit]
arguments:
  - prefix: --out
    valueFrom: $(runtime.outdir)/out
  - prefix: --log-file
    valueFrom: $(runtime.outdir)/pathreliability.log
    position: -1

inputs:
  cdm:
    type: Directory?
    doc: Dataset in the EUCAIM Common Data Model (imaging_data/ and clinical_mandatory_view.csv).
    inputBinding: {prefix: --cdm}
  label_column:
    type: string?
    doc: Column of the clinical table that holds the class of each patient (with cdm).
    inputBinding: {prefix: --label-column}
  label_table:
    type: File?
    doc: Clinical table to read the labels from, if not the dataset's own.
    inputBinding: {prefix: --label-table}
  data:
    type: Directory?
    doc: Labelled patch set, one subdirectory per class (instead of cdm).
    inputBinding: {prefix: --data}
  adapter:
    type: string?
    default: /app/examples/toy_encoder.py:Colour
    doc: Encoder adapter, path/to/file.py:ClassName. The default is a toy encoder for tests.
    inputBinding: {prefix: --adapter}
  builtin:
    type: string?
    doc: Standard model, timm:<name> or torchvision:<name>, instead of adapter (needs network access).
    inputBinding: {prefix: --builtin}
  far_cdm:
    type: Directory?
    doc: Second dataset, from another organ or source, in the Common Data Model.
    inputBinding: {prefix: --far-cdm}
  far_data:
    type: Directory?
    doc: Second dataset as a directory of patches.
    inputBinding: {prefix: --far-data}
  artefact_classes:
    type: string[]?
    doc: Classes that are not diagnostic tissue.
    inputBinding: {prefix: --artefact-classes}
  ordinal:
    type: boolean?
    doc: The classes are ordered grades, in the order of their names.
    inputBinding: {prefix: --ordinal}
  mpp:
    type: float?
    doc: Resolution of the whole-slide frames to use, micrometres per pixel (default 0.5).
    inputBinding: {prefix: --mpp}
  frames_per_series:
    type: int?
    doc: Tissue frames taken from each DICOM series, at most (default 100).
    inputBinding: {prefix: --frames-per-series}
  blur:
    type: float[]?
    doc: Blur sigmas, in pixels of a 224 x 224 input (default 1 2 3).
    inputBinding: {prefix: --blur}
  jobs:
    type: int?
    doc: Parallel workers (default all cores).
    inputBinding: {prefix: --jobs}

outputs:
  out:
    type: Directory
    doc: report.html, report.json, embeddings.npz, gate.npz and gate.json.
    outputBinding: {glob: out}
  report_json:
    type: File
    outputBinding: {glob: out/report.json}
  report_html:
    type: File
    outputBinding: {glob: out/report.html}
  gate:
    type: File
    outputBinding: {glob: out/gate.npz}
  log:
    type: File
    outputBinding: {glob: pathreliability.log}
