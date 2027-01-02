"""Every test works on its own temporary folders, and none can reach a provider: building a real client fails."""

from __future__ import annotations

import pytest

from cutoff import paths, providers


@pytest.fixture(autouse=True)
def isolated(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("store")
    for name in ("PRIVATE", "OUTPUTS", "PREREG"):
        monkeypatch.setattr(paths, name, root / name.lower())

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to build a real API client")

    for name in ("Anthropic", "OpenAI"):
        monkeypatch.setattr(providers, name, refuse)
    yield root
