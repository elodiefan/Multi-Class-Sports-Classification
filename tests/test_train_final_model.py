from pathlib import Path

import numpy as np
import pandas as pd

import train_final_model as final_model


def test_select_refit_rows_keeps_all_labelled_responses_after_selection():
    raw = pd.DataFrame(
        {
            "id": np.repeat(np.arange(1, 291), 3),
            "label": np.tile(["Baseball", "Basketball", "Soccer"], 290),
        }
    )

    selected = final_model.select_refit_rows(raw)

    assert len(selected) == 870
    assert selected.index.tolist() == raw.index.tolist()
    assert selected["id"].nunique() == 290


def test_publish_pred_writes_one_verified_payload_to_both_submission_locations(
    tmp_path, monkeypatch
):
    candidate = tmp_path / "candidate.py"
    candidate.write_bytes(b"verified predictor\n")
    code_pred = tmp_path / "code" / "pred.py"
    root_pred = tmp_path / "pred.py"
    monkeypatch.setattr(final_model, "OUTPUT_PRED", code_pred)
    monkeypatch.setattr(final_model, "SUBMISSION_PRED", root_pred, raising=False)

    published = final_model.publish_pred(candidate)

    assert published == (code_pred, root_pred)
    assert code_pred.read_bytes() == b"verified predictor\n"
    assert root_pred.read_bytes() == b"verified predictor\n"
