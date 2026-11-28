from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
import pytest

from ems.config import Settings
from ems.schema import metadata


@pytest.fixture
def db(tmp_path):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def cfg(tmp_path):
    return Settings(_env_file=None, database_url="sqlite://", allow_unauthenticated=True,
                    artifact_dir=tmp_path, training_days=110, areas="DK1,DK2", model_threads=2)
