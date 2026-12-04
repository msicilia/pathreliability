# FEMBundle (EUCAIM tool template, metadata/FEM/fembundle.schema.yaml)
cwlVersion: v1.2
class: FEMBundle

id: pathreliability-audit-bundle
label: PathReliability audit bundle
doc: One audit of one encoder on one dataset, run where the dataset is.

mode: standalone

tasks:
  - task_id: pathreliability-audit
    role: worker
    multiplicity:
      type: single
      doc: One audit per dataset.

shared_inputs:
  - id: cdm
    type: Directory
    doc: Dataset in the EUCAIM Common Data Model.
    required: true
    default: null
    hidden: false
    constraints: {}
    targets:
      - task_id: pathreliability-audit
        task_input_name: cdm
  - id: label_column
    type: string
    doc: Column of the clinical table that holds the class of each patient.
    required: true
    default: cancer_condition_histology_morphology
    hidden: false
    constraints: {}
    targets:
      - task_id: pathreliability-audit
        task_input_name: label_column

shared_outputs:
  - id: report_html
    type: File
    doc: The audit report.
    source: {task_id: pathreliability-audit, task_output_name: report_html}
  - id: report_json
    type: File
    doc: Every measured value.
    source: {task_id: pathreliability-audit, task_output_name: report_json}

dependencies: []

metadata:
  author: Antonello Conelli, Miguel-Angel Sicilia, Elena García-Barriocanal, Alberto Nogales (IRYCIS)
  version: "0.3.0"
  version_control:
    repository: https://github.com/msicilia/pathreliability
    branch: main
    tag: v0.3.0
  compliance:
    data_classification: private
