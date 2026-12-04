# FEMWorkflow (EUCAIM tool template, metadata/FEM/femworkflow.schema.yaml)
cwlVersion: v1.2
class: FEMWorkflow

id: pathreliability-workflow
label: PathReliability
doc: >-
  Audits the reliability of a frozen image encoder on a pathology dataset of one node
  and fits an abstention gate for it. The data do not leave the node; the outputs are a
  report and the gate.

execution_sites:
  - alias: data_site
    kind: single
    selection: user
    value: null
    doc: Node that holds the dataset.

bundles:
  - bundle_id: pathreliability-audit-bundle
    doc: The audit.
    site_bindings:
      - role: worker
        site: data_site

inputs:
  - id: cdm
    type: Directory
    doc: Dataset in the EUCAIM Common Data Model, with whole-slide images in DICOM.
    required: true
    default: null
    hidden: false
    scope: per_node
    constraints: {}
    targets:
      - bundle_id: pathreliability-audit-bundle
        bundle_input_name: cdm
  - id: label_column
    type: string
    doc: Column of clinical_mandatory_view.csv that holds the class of each patient.
    required: true
    default: cancer_condition_histology_morphology
    hidden: false
    scope: global
    constraints: {}
    targets:
      - bundle_id: pathreliability-audit-bundle
        bundle_input_name: label_column

outputs:
  - id: report_html
    type: File
    doc: The audit report.
    source: {bundle_id: pathreliability-audit-bundle, bundle_output_name: report_html}
  - id: report_json
    type: File
    doc: Every measured value, with the reference ranges of the method paper.
    source: {bundle_id: pathreliability-audit-bundle, bundle_output_name: report_json}

connections: []

metadata:
  author: Antonello Conelli, Miguel-Angel Sicilia, Elena García-Barriocanal, Alberto Nogales (IRYCIS)
  version: "0.3.0"
  apps: {}
  version_control:
    repository: https://github.com/msicilia/pathreliability
    branch: main
