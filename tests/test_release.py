import pandas as pd
import pytest

from skinbench.data.release import contiguous_block, insert_block, withheld_mask


def _loso_like() -> pd.DataFrame:
    return pd.DataFrame({
        "image_id": ["ham10000:a", "bcn20000:b", "ddi:x1", "ddi:x2", "pad_ufes_20:c"],
        "cohort": ["ham10000", "bcn20000", "ddi", "ddi", "pad_ufes_20"],
        "group": ["ham10000:l:1", "bcn20000:l:2", "ddi:x1:i", "ddi:x2:i", "pad_ufes_20:p:3"],
        "outer": ["ham10000", "bcn20000", "ddi", "ddi", "pad_ufes_20"],
        "inner_ddi": ["0", "1", "-1", "-1", "2"],
    })


def test_mask_finds_ids_and_cohort_names_but_not_column_names():
    m = withheld_mask(_loso_like(), ["ddi"])
    assert m.tolist() == [False, False, True, True, False]


def test_mask_catches_pairs_naming_one_withheld_image():
    pairs = pd.DataFrame({"image_a": ["ham10000:a", "ham10000:a"], "cohort_a": ["ham10000", "ham10000"],
                          "image_b": ["ddi:x1", "bcn20000:b"], "cohort_b": ["ddi", "bcn20000"],
                          "phash_dist": [4, 2]})
    assert withheld_mask(pairs, ["ddi"]).tolist() == [True, False]


def test_mask_ignores_lookalike_prefixes():
    df = pd.DataFrame({"image_id": ["ddix:1", "xddi:2", "ddi"]})
    assert withheld_mask(df, ["ddi"]).tolist() == [False, False, True]


def test_remove_then_insert_round_trips():
    df = _loso_like()
    m = withheld_mask(df, ["ddi"])
    start = contiguous_block(m)
    assert start == 2
    back = insert_block(df[~m].reset_index(drop=True), df[m], start)
    pd.testing.assert_frame_equal(back, df)


def test_scattered_rows_are_refused():
    with pytest.raises(ValueError):
        contiguous_block(pd.Series([True, False, True]))
    assert contiguous_block(pd.Series([False, False])) is None
