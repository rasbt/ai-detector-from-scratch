
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from ai_detector.registry import model_registry, artifact_status


@pytest.fixture
def model_spec(tmp_path):
    spec = model_registry(tmp_path)["distilbert"]
    spec.artifact_path.mkdir(parents=True)

    (spec.artifact_path / "detector-config.json").write_text(
        "{}", encoding="utf-8"
    )

    (spec.artifact_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"layer": "model-00001-of-00001.safetensors"}}',
        encoding="utf-8",
    )

    return spec


def test_missing_sharded_weights_are_not_ready(model_spec):
    result = artifact_status(model_spec)

    assert result == (False, "model weights are missing")


def test_existing_sharded_weights_are_ready(model_spec):
    weight_file = (
        model_spec.artifact_path / "model-00001-of-00001.safetensors"
    )
    weight_file.touch()

    result = artifact_status(model_spec)

    assert result == (True, "ready")


def test_partially_missing_sharded_weights_are_not_ready(model_spec):
    index_file = model_spec.artifact_path / "model.safetensors.index.json"

    index_file.write_text(
        '{"weight_map": {'
        '"layer1": "model-00001-of-00002.safetensors",'
        '"layer2": "model-00002-of-00002.safetensors"'
        '}}',
        encoding="utf-8",
    )

    (model_spec.artifact_path / "model-00001-of-00002.safetensors").touch()

    result = artifact_status(model_spec)

    assert result == (False, "model weights are missing")
