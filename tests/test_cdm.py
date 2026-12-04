"""Datasets in the EUCAIM Common Data Model, and the behaviour the EUCAIM platform requires."""
import csv
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("pydicom")

from cdm_synthetic import CLASSES, LABEL_COLUMN, make_cdm  # noqa: E402
from pathreliability.__main__ import main  # noqa: E402
from pathreliability.cdm import list_cdm, read_frame, tissue_fraction  # noqa: E402
from test_cli import ADAPTER  # noqa: E402

SLOW_ADAPTER = ADAPTER + '''

class Slow(Colour):
    def embed(self, batch):
        import time
        time.sleep(0.5)
        return super().embed(batch)
'''


@pytest.fixture(scope="module")
def cdm(tmp_path_factory):
    root = tmp_path_factory.mktemp("cdm")
    make_cdm(str(root), patients_per_class=6)
    return str(root)


def test_frames_labels_and_patients(cdm):
    refs, labels, classes, patients = list_cdm(cdm, LABEL_COLUMN)
    assert classes == sorted(CLASSES)
    # 18 patients, 12 tissue frames each (the background row of 4 x 4 frames is skipped)
    assert len(refs) == 18 * 12 and len(np.unique(patients)) == 18
    assert all("level-0.dcm::" in r for r in refs)              # 0.5 um per pixel
    first = read_frame(refs[0])
    assert first.shape == (64, 64, 3) and tissue_fraction(first) > 0.9
    colour = np.array(CLASSES[classes[labels[0]]])
    assert np.abs(first.reshape(-1, 3).mean(0) - colour).max() < 40
    for p in np.unique(patients):                                # one label per patient
        assert len(np.unique(labels[patients == p])) == 1


def test_resolution_and_limits(cdm):
    refs = list_cdm(cdm, LABEL_COLUMN, mpp=1.0)[0]
    assert all("level-1.dcm::" in r for r in refs)
    assert not any("thumbnail" in r for r in list_cdm(cdm, mpp=4.0)[0])
    refs, labels, _, patients = list_cdm(cdm, LABEL_COLUMN, frames_per_series=5)
    assert len(refs) == 18 * 5


def test_unlabelled_patients_and_errors(cdm, tmp_path):
    table = tmp_path / "labels.csv"
    with open(os.path.join(cdm, "clinical_mandatory_view.csv")) as f:
        rows = list(csv.DictReader(f))
    rows[0][LABEL_COLUMN] = ""
    with open(table, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    refs, _, _, patients = list_cdm(cdm, LABEL_COLUMN, label_table=str(table))
    assert rows[0]["patient_id"] not in patients and len(np.unique(patients)) == 17
    with pytest.raises(ValueError, match="no column"):
        list_cdm(cdm, "no_such_column")
    with pytest.raises(NotADirectoryError):
        list_cdm(str(tmp_path / "missing"), LABEL_COLUMN)


def test_index_json(cdm, tmp_path):
    """A materialised dataset described by index.json, with hashed subject names."""
    imaging = os.path.join(cdm, "imaging_data")
    studies = [{"studyId": "study-1", "subjectName": p, "path": f"{p}/study-1",
                "series": [{"folderName": "series-1"}]} for p in sorted(os.listdir(imaging))]
    root = tmp_path / "materialised"
    os.symlink(imaging, root, target_is_directory=True)
    index = tmp_path / "index_root"
    index.mkdir()
    for s in studies:
        os.makedirs(index / s["subjectName"], exist_ok=True)
        os.symlink(os.path.join(imaging, s["path"]), index / s["path"])
    (index / "index.json").write_text(json.dumps(studies))
    refs, labels, classes, patients = list_cdm(
        str(index), LABEL_COLUMN, label_table=os.path.join(cdm, "clinical_mandatory_view.csv"))
    assert len(refs) == 18 * 12 and classes == sorted(CLASSES)


def test_audit_and_apply_on_cdm(cdm, tmp_path):
    adapter = tmp_path / "colour.py"
    adapter.write_text(ADAPTER)
    out = tmp_path / "out"
    assert main(["audit", "--adapter", f"{adapter}:Colour", "--cdm", cdm,
                 "--label-column", LABEL_COLUMN, "--far-cdm", cdm, "--blur", "1",
                 "--bootstrap", "20", "--jobs", "1", "--out", str(out)]) == 0
    report = json.loads((out / "report.json").read_text())
    assert report["data"]["classes"] == sorted(CLASSES)
    assert report["data"]["groups"]["n_test"] > 0
    with np.load(out / "embeddings.npz", allow_pickle=True) as d:
        assert len(set(d["groups_train"]) & set(d["groups_test"])) == 0
        assert str(d["paths_train"][0]).startswith("imaging_data/")
    decisions = tmp_path / "decisions.csv"
    assert main(["apply", "--gate", str(out / "gate.npz"), "--adapter", f"{adapter}:Colour",
                 "--cdm", cdm, "--out", str(decisions)]) == 0
    with open(decisions) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 18 * 12 and {r["decision"] for r in rows} <= {"reject", "abstain",
                                                                       "predict"}


def test_cdm_argument_errors(cdm, tmp_path):
    adapter = tmp_path / "colour.py"
    adapter.write_text(ADAPTER)
    base = ["audit", "--adapter", f"{adapter}:Colour", "--out", str(tmp_path / "o")]
    assert main(base + ["--cdm", cdm]) == 2                                  # no label column
    assert main(base + ["--cdm", cdm, "--data", cdm, "--label-column", LABEL_COLUMN]) == 2
    assert main(base + ["--cdm", cdm, "--label-column", LABEL_COLUMN,
                        "--group-pattern", "(p)"]) == 2


def test_sigterm_and_heartbeat(cdm, tmp_path):
    """SIGTERM stops a run with exit code 143 and a message; the heartbeat file is kept."""
    adapter = tmp_path / "slow.py"
    adapter.write_text(SLOW_ADAPTER)
    beat = tmp_path / "heartbeat"
    env = dict(os.environ, PATHRELIABILITY_HEARTBEAT=str(beat))
    proc = subprocess.Popen(
        [sys.executable, "-m", "pathreliability", "audit", "--adapter", f"{adapter}:Slow",
         "--cdm", cdm, "--label-column", LABEL_COLUMN, "--out", str(tmp_path / "o")],
        env=env, stderr=subprocess.PIPE, text=True)
    deadline = time.time() + 60
    while not beat.exists() and time.time() < deadline:
        time.sleep(0.2)
    time.sleep(2)
    proc.send_signal(signal.SIGTERM)
    _, err = proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM
    assert "stopped by SIGTERM" in err
    assert beat.exists()
    assert not list((tmp_path / "o").glob("*.partial.npz"))
