# Integration test

`example_input/ds-1` is a synthetic dataset in the EUCAIM Common Data Model: 18 patients of
three classes (column `cancer_condition_histology_morphology` of
`clinical_mandatory_view.csv`), each with one whole-slide image in DICOM (VL Whole Slide
Microscopy Image Storage, JPEG baseline frames, a full-resolution instance at 0.5 µm per pixel,
a half-resolution instance and a thumbnail). It contains no real data and is written by
`eucaim/make_test_data.py` of the tool's repository.

The test runs the audit with the toy encoder installed in the image, which needs no model
weights and no network:

```bash
mkdir -p out && chmod 777 out
docker run --rm --user 4321:4321 --network none \
  -v "$PWD/example_input:/data:ro" -v "$PWD/out:/output" \
  harbor.eucaim.cancerimage.eu/processing-tools/pathreliability:0.3.0 \
  pathreliability audit --adapter /app/examples/toy_encoder.py:Colour \
  --cdm /data/ds-1 --label-column cancer_condition_histology_morphology --out /output
python3 check_output.py out
```

`check_output.py` compares `out/` with `example_output/` and exits with 0 when they match (see
`example_output/description.md`). The tool's CI runs this test on every build of the image.
