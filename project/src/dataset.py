"""Read-only validation, audited alignment, participant split, and block labels."""
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit

PHYSIOLOGY = ["HR", "RMSSD", "SCL"]
MOUSE = ["SnMouseAct", "SnLeftClicked", "SnRightClicked", "SnDoubleClicked",
         "SnWheel", "SnDragged", "SnMouseDistance"]
KEYBOARD = ["SnKeyStrokes", "SnChars", "SnSpecialKeys", "SnDirectionKeys",
            "SnErrorKeys", "SnShortcutKeys", "SnSpaces"]
FEATURES = PHYSIOLOGY + MOUSE + KEYBOARD
KEY = ["participant_id", "block", "condition"]
TLX = ["MentalDemand", "PhysicalDemand", "TemporalDemand", "Effort", "Performance", "Frustration"]


def normalize_timestamp(value):
    """Repair the seven source timestamps with lost trailing zeros, not arbitrary dates."""
    value = str(value)
    if re.fullmatch(r"\d{8}T\d{3}", value):
        value = value.ljust(18, "0")
    if not re.fullmatch(r"\d{8}T\d{9}", value):
        raise ValueError(f"Unsupported timestamp: {value}")
    pd.to_datetime(value, format="%Y%m%dT%H%M%S%f", errors="raise")
    return value


def _read_sensor(path, block_name, required, report):
    data = pd.read_csv(path)
    expected = ["PP", block_name, "Condition", "timestamp", *required]
    if not set(expected).issubset(data):
        raise ValueError(f"Missing columns in {path.name}: {set(expected) - set(data)}")
    # The source contains explanatory/blank spreadsheet columns; log, then select explicitly.
    report["ignored_columns"] = [c for c in data if c not in expected]
    data = data[expected].copy()
    if not data.PP.str.fullmatch(r"PP(?:[1-9]|1\d|2[0-5])").all():
        raise ValueError("Invalid participant ID")
    if not data.Condition.isin(["N", "I", "T", "R"]).all():
        raise ValueError("Unexpected condition")
    if not data[block_name].isin([1, 2, 3]).all():
        raise ValueError("Unexpected block")
    before = data.timestamp.copy()
    data["timestamp"] = data.timestamp.map(normalize_timestamp)
    report["timestamp_repairs"] = [
        {"participant_id": data.at[i, "PP"], "before": before.at[i], "after": data.at[i, "timestamp"]}
        for i in data.index[before.ne(data.timestamp)]]
    if data.duplicated(["PP", "timestamp"]).any():
        raise ValueError("Duplicate participant/timestamp keys; refusing many-to-many join")
    report["rows"] = len(data)
    report["conditions"] = {str(k): int(v) for k, v in data.Condition.value_counts().items()}
    report["missing_markers"] = {}
    for name in required:
        raw = data[name]
        numeric = pd.to_numeric(raw, errors="coerce")
        unknown = numeric.isna() & raw.notna() & ~raw.astype(str).isin(["#VALUE!", "?", "NaN"])
        if unknown.any():
            raise ValueError(f"Unrecognized numeric values in {name}: {raw[unknown].tolist()[:5]}")
        # 999 is confirmed by the physiology sheet. For computer data it is a
        # missing-modality marker only when the entire computer row is 999.
        report["missing_markers"][name] = {"numeric_999": int(numeric.eq(999).sum()),
                                           "invalid_or_empty": int(numeric.isna().sum())}
        data[name] = numeric
    data = data.rename(columns={"PP": "participant_id", block_name: "block", "Condition": "condition"})
    return data


def build_dataset(raw_dir, conditions=("N", "I", "T")):
    audit = {"physiology": {}, "computer": {}}
    phys = _read_sensor(raw_dir / "physiology.csv", "C", PHYSIOLOGY, audit["physiology"])
    comp = _read_sensor(raw_dir / "computer.csv", "Blok", MOUSE + KEYBOARD, audit["computer"])
    # Two application counters are intentionally excluded: only physiology, mouse, keyboard.
    phys[PHYSIOLOGY] = phys[PHYSIOLOGY].replace(999, np.nan)
    missing_computer = comp[MOUSE + KEYBOARD].eq(999).all(axis=1)
    audit["computer"]["all_999_rows"] = int(missing_computer.sum())
    comp.loc[missing_computer, MOUSE + KEYBOARD] = np.nan
    for table, names in [(phys, PHYSIOLOGY), (comp, MOUSE + KEYBOARD)]:
        if (table[names] < 0).any().any() or np.isinf(table[names].to_numpy()).any():
            raise ValueError("Negative or infinite sensor values")
    # Align on participant + exact repaired minute, then verify both session annotations.
    merged = phys.merge(comp, on=["participant_id", "timestamp"], how="outer",
                        suffixes=("_phys", "_comp"), indicator=True, validate="one_to_one")
    both = merged._merge.eq("both")
    for name in ["block", "condition"]:
        if merged.loc[both, f"{name}_phys"].ne(merged.loc[both, f"{name}_comp"]).any():
            raise ValueError(f"Sensor annotations disagree on {name}")
        merged[name] = merged[f"{name}_phys"].where(merged[f"{name}_phys"].notna(), merged[f"{name}_comp"])
    audit["alignment"] = {str(k): int(v) for k, v in merged._merge.value_counts().items()}
    audit["alignment"]["unmatched_minutes"] = merged.loc[~both, ["participant_id", "timestamp"]].to_dict("records")
    # Every repair must have a matching full timestamp in the other source table.
    for item in audit["physiology"]["timestamp_repairs"]:
        if not ((comp.participant_id == item["participant_id"]) & (comp.timestamp == item["after"])).any():
            raise ValueError("Timestamp repair lacks corroboration in computer table")
    audit["excluded_relax_minutes"] = int(merged.condition.eq("R").sum())
    merged = merged.loc[merged.condition.isin(conditions), [*KEY, "timestamp", *FEATURES]].copy()
    merged["block"] = merged.block.astype(int)
    merged["row_id"] = merged.participant_id + ":" + merged.timestamp

    raw_q = pd.read_csv(raw_dir / "questionnaires.tsv", sep="\t")
    valid_id = raw_q.PP.astype(str).str.fullmatch(r"(?:[1-9]|1\d|2[0-5])")
    audit["questionnaires"] = {"raw_rows": len(raw_q), "excluded_blank_or_pilot_rows": int((~valid_id).sum())}
    q = raw_q.loc[valid_id, ["PP", "Blok", "Condition", "MentalEffort", *TLX]].copy()
    q = q.rename(columns={"PP": "participant_id", "Blok": "block", "Condition": "condition"})
    q["participant_id"] = "PP" + q.participant_id.astype(str)
    q["block"] = q.block.astype(int)
    if q.duplicated(KEY).any() or q[["MentalEffort", *TLX]].isna().any().any():
        raise ValueError("Missing or duplicate block questionnaire labels")
    if not q.condition.isin(conditions).all() or len(q) != 75:
        raise ValueError("Expected the 75 non-pilot work-block questionnaires")
    if not q[TLX].apply(lambda s: s.between(0, 10)).all().all():
        raise ValueError("NASA-TLX subscale outside the exported 0..10 range")
    # Preserve MentalEffort in source units; do not silently assume the printed
    # 0..150 RSME scale has the same units as the exported questionnaire values.
    if not q.MentalEffort.between(0, 150).all():
        raise ValueError("Invalid mental-effort rating")
    # Performance, not Performance(recoded), has Good->Poor orientation in the booklet.
    # This is an unweighted descriptive audit score, NOT the weighted NASA-TLX.
    q["nasa_tlx_unweighted"] = q[TLX].mean(axis=1)
    data = merged.merge(q, on=KEY, how="left", validate="many_to_one", indicator=True)
    if not data._merge.eq("both").all():
        raise ValueError("Work minutes without matching block questionnaires")
    data = data.drop(columns="_merge").sort_values(["participant_id", "timestamp"]).reset_index(drop=True)
    audit["questionnaires"]["work_blocks"] = len(q)
    audit["questionnaires"]["rsme_range_source_units"] = [float(q.MentalEffort.min()), float(q.MentalEffort.max())]
    audit["missing_features_before_eligibility_filter"] = {c: int(data[c].isna().sum()) for c in FEATURES}
    audit["duplicate_row_ids"] = int(data.row_id.duplicated().sum())
    audit["duplicate_feature_rows"] = int(data[FEATURES].duplicated().sum())
    unobservable = data[FEATURES].isna().all(axis=1)
    audit["all_features_missing_rows"] = int(unobservable.sum())
    audit["excluded_all_features_missing_row_ids"] = data.loc[unobservable, "row_id"].tolist()
    # A minute without either modality cannot support a prediction. This fixed
    # eligibility rule is applied before splitting, independently of labels.
    data = data.loc[~unobservable].reset_index(drop=True)
    audit["missing_features"] = {c: int(data[c].isna().sum()) for c in FEATURES}
    audit["rows"] = len(data)
    audit["participants"] = int(data.participant_id.nunique())
    audit["blocks"] = int(data[KEY].drop_duplicates().shape[0])
    if audit["duplicate_row_ids"]:
        raise ValueError("Duplicate observations")
    return data, audit


def split_participants(data, seed, test_fraction=.2, validation_fraction=.2):
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError("Invalid participant split fractions")
    work = data.copy(deep=True)
    trainval, test = next(GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
                          .split(work, groups=work.participant_id))
    tv = work.iloc[trainval]
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=validation_fraction / (1 - test_fraction),
                                        random_state=seed).split(tv, groups=tv.participant_id))
    work["split"] = ""
    work.loc[work.index[trainval[train]], "split"] = "train"
    work.loc[work.index[trainval[val]], "split"] = "validation"
    work.loc[work.index[test], "split"] = "test"
    if work.groupby("participant_id").split.nunique().max() != 1 or work.split.eq("").any():
        raise AssertionError("Participant leakage or unassigned row")
    return work


def assign_labels(data):
    work = data.copy(deep=True)
    blocks = work.drop_duplicates(KEY)
    training = blocks.loc[blocks.split.eq("train")]
    threshold = float(training.MentalEffort.median())
    work["label"] = work.MentalEffort.ge(threshold).astype(int)
    nasa_threshold = float(training.nasa_tlx_unweighted.median())
    nasa_label = blocks.nasa_tlx_unweighted.ge(nasa_threshold).astype(int)
    rsme_label = blocks.MentalEffort.ge(threshold).astype(int)
    correlation = float(spearmanr(blocks.MentalEffort, blocks.nasa_tlx_unweighted).statistic)
    report = {"source": "MentalEffort (RSME) in the official block questionnaires",
              "rule": "High iff MentalEffort >= median of TRAINING block ratings; Low otherwise",
              "threshold_source_units": threshold, "threshold_fit_blocks": len(training),
              "fit_participants": sorted(training.participant_id.unique().tolist()),
              "ties": "High", "label_granularity": "one self-report per participant/work block",
              "not_used_as_inputs": [*KEY, "timestamp", "MentalEffort", *TLX, "nasa_tlx_unweighted"],
              "nasa_audit": {"role": "descriptive only; does not choose labels or model settings",
                             "score": "unweighted mean of six raw subscales; Performance is Good->Poor",
                             "training_block_median": nasa_threshold,
                             "all_block_label_agreement": float((nasa_label == rsme_label).mean()),
                             "all_block_spearman_with_rsme": correlation},
              "limitation": "Relative binary workload proxy, not a validated clinical cutoff or minute-level ground truth"}
    for split in ["train", "validation", "test"]:
        if work.loc[work.split.eq(split), "label"].nunique() != 2:
            raise ValueError(f"{split} lacks one class; report the split problem, do not search by test performance")
    return work, report
