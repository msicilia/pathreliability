# Expected outputs

| File | Contents |
|---|---|
| `report.json` | every measured value of the audit |
| `report.html` | the same audit for a reader |
| `gate.json`, `gate.npz` | the fitted abstention gate: its two thresholds and its parameters |
| `pathreliability.log` | the log of the run, as written to standard error (timestamps removed) |

The run is deterministic: the split into training and test patients, the folds that tune the
classifier and the bootstrap draws have fixed seeds. The numbers can still differ in their last
digits between processors and builds of the numerical libraries. `../check_output.py` therefore
compares `report.json` value by value with a tolerance (absolute 1e-4, relative 1e-3) and ignores
the input path (`data.source`) and the tool version. It also checks that the four output files
exist.

Properties to check when comparing by hand:

- `data.classes` is `CLIN1000061`, `CLIN1000062`, `CLIN1000063`;
- 216 patches from 18 patients (12 tissue frames per patient; the background row and the
  thumbnail are skipped); 168 training and 48 test patches, 14 and 4 patients, with no patient on
  both sides;
- the run ends with exit code 0, and the log states the number of patches and the labels.
