import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

import transfuse  # noqa: F401  the tests import .blood files

sys.path.insert(0, str(Path(__file__).parent / "packages"))


def pytest_configure(config):
    """Build in a separate folder, so that tests don't use extensions from an earlier run."""
    if not hasattr(
        config, "workerinput"
    ):  # the workers of a parallel run share this process's folder
        config.cache_folder = tempfile.mkdtemp()
        os.environ["TRANSFUSE_CACHE"] = os.path.join(config.cache_folder, "transfuse")
        os.environ["BLOOD_CACHE_DIR"] = os.path.join(config.cache_folder, "blood")


def pytest_unconfigure(config):
    if folder := getattr(config, "cache_folder", None):
        shutil.rmtree(folder, ignore_errors=True)


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An empty folder on the import path. Its modules are unloaded afterwards."""
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path
    for name in set(sys.modules) - before:
        del sys.modules[name]
