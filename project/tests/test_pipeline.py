"""Checks against participant/label leakage and corrupted numeric/schema input."""
import copy

import numpy as np
import pandas as pd
import pytest

from project.src.dataset import FEATURES, assign_labels, normalize_timestamp, split_participants
from project.src.preprocessing import Preprocessor
from project.src.predict import predict_frame


def test_preprocessing_uses_training_only_and_preserves_input():
    train = pd.DataFrame({name: [1., 3., np.nan, 5.] for name in FEATURES})
    test = pd.DataFrame({name: [np.nan, 1_000_000.] for name in FEATURES})
    train_copy, test_copy = train.copy(deep=True), test.copy(deep=True)
    cleaner = Preprocessor(0, 1).fit(train)
    state = copy.deepcopy(cleaner.summary())
    output = cleaner.transform(test)
    # Missing values use train median=3; the extreme test value clips at train max=5.
    expected = cleaner.scaler_.transform(pd.DataFrame({name: [3., 5.] for name in FEATURES}))
    np.testing.assert_allclose(output, expected, rtol=1e-6)
    assert cleaner.summary() == state
    pd.testing.assert_frame_equal(train, train_copy)
    pd.testing.assert_frame_equal(test, test_copy)


def test_rejects_reordered_features_and_all_missing_training_feature():
    frame = pd.DataFrame({name: [1., 2.] for name in FEATURES})
    cleaner = Preprocessor().fit(frame)
    with pytest.raises(ValueError, match="order"):
        cleaner.transform(frame[FEATURES[::-1]])
    frame[FEATURES[0]] = np.nan
    with pytest.raises(ValueError, match="completely missing"):
        Preprocessor().fit(frame)


def test_labels_use_training_blocks_once_not_minutes_or_test_ratings():
    rows = []
    for participant, split, ratings in [("PP1", "train", [2., 8.]),
                                         ("PP2", "validation", [1., 9.]),
                                         ("PP3", "test", [0., 100.])]:
        for block, rating in enumerate(ratings, start=1):
            for minute in range(10 if rating == 2 else 1):
                rows.append({"participant_id": participant, "block": block,
                             "condition": "N" if block == 1 else "T", "split": split,
                             "MentalEffort": rating, "nasa_tlx_unweighted": rating / 10})
    data = pd.DataFrame(rows)
    labelled, policy = assign_labels(data)
    assert policy["threshold_source_units"] == 5.
    assert policy["threshold_fit_blocks"] == 2
    changed = data.copy()
    changed.loc[changed.split.eq("test"), "MentalEffort"] = [-100., 1000.]
    _, changed_policy = assign_labels(changed)
    assert changed_policy["threshold_source_units"] == policy["threshold_source_units"]
    assert labelled.loc[labelled.split.eq("train"), "label"].tolist() == [0] * 10 + [1]


def test_split_keeps_all_minutes_of_participant_together_and_is_repeatable():
    frame = pd.DataFrame({"participant_id": [f"PP{i}" for i in range(1, 26) for _ in range(3)]})
    first = split_participants(frame, seed=42)
    second = split_participants(frame, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert first.groupby("participant_id").split.nunique().eq(1).all()
    assert first.groupby("split").participant_id.nunique().to_dict() == {
        "test": 5, "train": 15, "validation": 5}


def test_timestamp_repairs_only_supported_trailing_zero_loss():
    assert normalize_timestamp("20121009T162") == "20121009T162000000"
    assert normalize_timestamp("20121009T162000000") == "20121009T162000000"
    with pytest.raises(ValueError):
        normalize_timestamp("20121009T16")
    with pytest.raises(ValueError):
        normalize_timestamp("20121309T162000000")


def test_prediction_rejects_source_markers_and_entirely_missing_input(tmp_path):
    frame = pd.DataFrame({name: [1.] for name in FEATURES})
    frame["HR"] = 999
    with pytest.raises(ValueError, match="Raw missing markers"):
        predict_frame(frame, tmp_path)
    frame = pd.DataFrame(np.nan, index=[0], columns=FEATURES)
    with pytest.raises(ValueError, match="all modalities missing"):
        predict_frame(frame, tmp_path)
