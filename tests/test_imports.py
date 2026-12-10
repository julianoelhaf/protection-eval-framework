"""Import smoke test for the whole ``protection_eval`` package.

Walks every submodule and imports it. Catches breakage such as stale imports
(e.g. the historical ``dl_psp`` -> ``protection_eval`` rename) and packaging regressions
that would otherwise only surface at runtime.
"""

import importlib
import pkgutil

import pytest

import protection_eval

MODULES = sorted(info.name for info in pkgutil.walk_packages(protection_eval.__path__, prefix="protection_eval."))


def test_package_has_submodules():
    assert MODULES, "no submodules discovered under protection_eval"


@pytest.mark.parametrize("module_name", MODULES)
def test_module_imports(module_name):
    importlib.import_module(module_name)
