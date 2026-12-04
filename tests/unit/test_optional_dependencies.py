import importlib
import sys

import pytest


@pytest.fixture
def without_xgboost(monkeypatch):
    monkeypatch.setitem(sys.modules, "xgboost", None)
    for name in [name for name in sys.modules if name.startswith("winprob")]:
        monkeypatch.delitem(sys.modules, name)


@pytest.mark.parametrize(
    "module",
    ["winprob.cli.app", "winprob.eval.run", "winprob.seq.run", "winprob.api.app"],
)
def test_training_and_serving_modules_import_without_xgboost(without_xgboost, module):
    importlib.import_module(module)


def test_xgboost_comparison_needs_xgboost_installed(without_xgboost):
    with pytest.raises(ImportError):
        importlib.import_module("winprob.eval.xgboost_eval")
