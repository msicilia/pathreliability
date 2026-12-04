cwlVersion: v1.2
class: CommandLineTool
id: pathreliability-apply
label: PathReliability gate
doc: |
  Applies an abstention gate fitted by pathreliability-audit to new patches: each patch
  is rejected (unfamiliar), abstained on (low confidence) or predicted. The model and
  preprocessing must be those the gate was fitted with.

requirements:
  InlineJavascriptRequirement: {}
hints:
  DockerRequirement:
    dockerPull: ghcr.io/msicilia/pathreliability:0.3.0
  ResourceRequirement:
    coresMin: 1
    ramMin: 2048

baseCommand: [pathreliability, apply]
arguments:
  - prefix: --out
    valueFrom: $(runtime.outdir)/decisions.csv
  - prefix: --log-file
    valueFrom: $(runtime.outdir)/pathreliability.log
    position: -1

inputs:
  gate:
    type: File
    doc: gate.npz written by pathreliability-audit.
    inputBinding: {prefix: --gate}
  cdm:
    type: Directory?
    doc: New patches, as a dataset in the EUCAIM Common Data Model.
    inputBinding: {prefix: --cdm}
  data:
    type: Directory?
    doc: New patches, as a directory of images.
    inputBinding: {prefix: --data}
  adapter:
    type: string?
    default: /app/examples/toy_encoder.py:Colour
    doc: Encoder adapter, path/to/file.py:ClassName.
    inputBinding: {prefix: --adapter}
  builtin:
    type: string?
    doc: Standard model, timm:<name> or torchvision:<name> (needs network access).
    inputBinding: {prefix: --builtin}
  mpp:
    type: float?
    inputBinding: {prefix: --mpp}
  frames_per_series:
    type: int?
    inputBinding: {prefix: --frames-per-series}

outputs:
  decisions:
    type: File
    doc: "CSV: patch, decision (reject, abstain or predict), novelty, predicted_class, confidence."
    outputBinding: {glob: decisions.csv}
  log:
    type: File
    outputBinding: {glob: pathreliability.log}
