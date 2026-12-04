"""
make_test_data.py
=================
Writes the test dataset of the EUCAIM submission: a synthetic dataset in the EUCAIM
Common Data Model, 18 patients of three classes, each with one whole-slide image in
DICOM (see tests/cdm_synthetic.py). No real data.

    python eucaim/make_test_data.py        # writes eucaim/pathreliability/test/example_input/ds-1
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

from cdm_synthetic import make_cdm  # noqa: E402

if __name__ == "__main__":
    root = os.path.join(HERE, "pathreliability", "test", "example_input", "ds-1")
    shutil.rmtree(root, ignore_errors=True)
    make_cdm(root, patients_per_class=6, dataset_id="ds-1", seed=0)
    print(root)
