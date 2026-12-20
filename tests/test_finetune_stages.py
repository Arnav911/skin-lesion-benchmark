import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("finetune_script", Path(__file__).parents[1] / "scripts" / "finetune.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


def test_parse_stages():
    assert ft.parse_stages(None) is None
    assert ft.parse_stages("pad_ufes_20:inner0, pad_ufes_20:final") == {("pad_ufes_20", "inner0"),
                                                                       ("pad_ufes_20", "final")}
    for bad in ("pad_ufes_20", "pad_ufes_20:innerX", ":final", "a:test"):
        with pytest.raises(SystemExit):
            ft.parse_stages(bad)


def test_wanted():
    s = ft.parse_stages("a:inner1")
    assert ft.wanted(None, "a", "final") and ft.wanted(s, "a", "inner1")
    assert not ft.wanted(s, "a", "inner0") and not ft.wanted(s, "a", "final")
