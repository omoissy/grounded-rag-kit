import shutil
from pathlib import Path

import pytest

from grounded_rag import RAG, Config

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixture_cfg(tmp_path) -> Config:
    docs = tmp_path / "docs"
    shutil.copytree(FIXTURES / "docs", docs)
    return Config.load(FIXTURES / "config.yaml", docs_dir=str(docs), index_dir=str(tmp_path / "index"))


@pytest.fixture
def rag(fixture_cfg) -> RAG:
    r = RAG(fixture_cfg)
    r.index()
    return r
