import pytest

from scripts.register_model import ensure_real_file, metrics_from_info


def test_metrics_from_info_uses_the_same_names_as_train_py():
    info = {
        "run": "run-2",
        "precision": 0.94,
        "recall": 0.88,
        "mAP50": 0.92,
        "mAP50-95": 0.73,
        "CTHeadMap50-95": 0.61,
    }

    assert metrics_from_info(info) == {
        "precision": 0.94,
        "recall": 0.88,
        "mAP50": 0.92,
        "mAP50_95": 0.73,
        "mAP50_95/CTHead": 0.61,
    }


def test_lfs_pointer_is_rejected(tmp_path):
    pointer = tmp_path / "best.onnx"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 1\n")

    with pytest.raises(SystemExit, match="Git LFS"):
        ensure_real_file(pointer)
