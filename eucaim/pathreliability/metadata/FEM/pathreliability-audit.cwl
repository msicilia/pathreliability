# FEMTask (EUCAIM tool template, metadata/FEM/femtask.schema.yaml)
cwlVersion: v1.2
class: FEMTask

id: pathreliability-audit
label: PathReliability audit
doc: >-
  Reliability audit of a frozen image encoder on a pathology dataset in the EUCAIM
  Common Data Model. Whole-slide images in DICOM are read frame by frame, labels come
  from one column of the clinical table (patient level) and whole patients are held out
  for testing. Reports out-of-distribution detection, calibration, selective prediction
  and the effect of blur, and fits a two-threshold abstention gate.

requirements:
  - class: DockerRequirement
    dockerPull: harbor.eucaim.cancerimage.eu/processing-tools/pathreliability:0.3.0
  - class: ResourceRequirement
    coresMin: 2
    ramMin: 4096

baseCommand: [pathreliability, audit]

inputs:
  - id: cdm
    type: Directory
    doc: Dataset in the EUCAIM Common Data Model (imaging_data/ and clinical_mandatory_view.csv).
    required: true
    default: null
    hidden: false
    source: user
    inputBinding: {position: 1, prefix: --cdm, separate: true}
  - id: label_column
    type: string
    doc: Column of clinical_mandatory_view.csv that holds the class of each patient.
    required: true
    default: cancer_condition_histology_morphology
    hidden: false
    source: user
    inputBinding: {position: 2, prefix: --label-column, separate: true}
  - id: adapter
    type: string
    doc: >-
      Encoder adapter in the image, path/to/file.py:ClassName. The default is a toy
      encoder for integration tests; a real encoder is given by an image that adds its
      adapter and weights.
    required: true
    default: /app/examples/toy_encoder.py:Colour
    hidden: false
    source: user
    inputBinding: {position: 3, prefix: --adapter, separate: true}
  - id: mpp
    type: float
    doc: Resolution of the whole-slide frames to use, micrometres per pixel.
    required: false
    default: 0.5
    hidden: false
    source: user
    constraints: {min: 0.1, max: 10}
    inputBinding: {position: 4, prefix: --mpp, separate: true}
  - id: frames_per_series
    type: int
    doc: Tissue frames taken from each DICOM series, at most.
    required: false
    default: 100
    hidden: false
    source: user
    constraints: {min: 1}
    inputBinding: {position: 5, prefix: --frames-per-series, separate: true}
  - id: artefact_classes
    type: string[]
    doc: Classes that are not diagnostic tissue (optional).
    required: false
    default: null
    hidden: false
    source: user
    inputBinding: {position: 6, prefix: --artefact-classes, separate: true}
  - id: ordinal
    type: boolean
    doc: The classes are ordered grades, in the order of their names.
    required: false
    default: false
    hidden: false
    source: user
    inputBinding: {position: 7, prefix: --ordinal}
  - id: output_dir
    type: string
    doc: Directory where the report, embeddings and gate are written.
    required: true
    default: null
    hidden: true
    source: user
    inputBinding: {position: 8, prefix: --out, separate: true, valueFrom: $(runtime.outdir)}

outputs:
  - id: report_json
    type: File
    doc: Every measured value, with the paper's reference ranges.
    outputBinding: {glob: report.json}
  - id: report_html
    type: File
    doc: The audit for a reader.
    outputBinding: {glob: report.html}
  - id: gate
    type: File
    doc: The fitted abstention gate (gate.npz) and its thresholds (gate.json).
    outputBinding: {glob: "gate.*"}

expectedExitCode: 0

metadata:
  author: Antonello Conelli, Miguel-Angel Sicilia, Elena García-Barriocanal, Alberto Nogales (IRYCIS)
  version: "0.3.0"
  orchestrator:
    network: bridge
    additional_metadata:
      outgoing_connections: none with an adapter in the image; huggingface.co:443 only for --builtin models
