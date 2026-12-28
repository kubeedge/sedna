# Copyright 2026 The KubeEdge Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest

LIB_DIR = str(Path(__file__).resolve().parents[1])
if LIB_DIR not in sys.path:
    sys.path.insert(0, LIB_DIR)

if "colorlog" not in sys.modules:
    try:
        import colorlog  # noqa: F401
    except ModuleNotFoundError:
        _colorlog = types.ModuleType("colorlog")

        class _ColoredFormatter(logging.Formatter):
            def __init__(self, fmt=None, *args, **kwargs):
                super().__init__(fmt)

        _colorlog.ColoredFormatter = _ColoredFormatter
        sys.modules["colorlog"] = _colorlog

from sedna.datasources import CSVDataParse, JSONDataParse  # noqa: E402


def test_csv_parse_with_label_without_pycocotools(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)

    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "f1,f2,label\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8"
    )

    ds = CSVDataParse(data_type="train")
    ds.parse(str(csv_path), label="label")

    assert list(ds.x.columns) == ["f1", "f2"]
    assert ds.y.tolist() == [0, 1]


def test_csv_parse_without_label(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)

    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("f1,f2\n1.0,2.0\n3.0,4.0\n", encoding="utf-8")

    ds = CSVDataParse(data_type="test")
    ds.parse(str(csv_path))

    assert list(ds.x.columns) == ["f1", "f2"]
    assert len(ds.x) == 2
    assert ds.y is None


def test_csv_parse_clears_stale_y_when_label_omitted(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)

    labeled = tmp_path / "labeled.csv"
    labeled.write_text("f1,f2,label\n1.0,2.0,1\n", encoding="utf-8")
    unlabeled = tmp_path / "unlabeled.csv"
    unlabeled.write_text("f1,f2\n3.0,4.0\n", encoding="utf-8")

    ds = CSVDataParse(data_type="test")
    ds.parse(str(labeled), label="label")
    assert ds.y.tolist() == [1]

    ds.parse(str(unlabeled))
    assert ds.y is None


def test_json_parse_imports_coco_lazily(tmp_path, monkeypatch):
    ann_path = tmp_path / "annotations" / "ann.json"
    ann_path.parent.mkdir(parents=True)
    ann_path.write_text("{}", encoding="utf-8")
    gt_file = tmp_path / "train" / "seq1" / "gt" / "gt_val_half.txt"
    gt_file.parent.mkdir(parents=True)
    gt_file.write_text("", encoding="utf-8")

    class FakeCOCO:
        def __init__(self, filepath):
            self.filepath = filepath

        def getImgIds(self):
            return [1]

        def getCatIds(self):
            return [7]

        def loadImgs(self, img_id):
            return [{
                "width": 640,
                "height": 480,
                "frame_id": 0,
                "video_id": 1,
                "file_name": "000001.jpg",
            }]

        def getAnnIds(self, imgIds, iscrowd=False):
            return [10]

        def loadAnns(self, anno_ids):
            return [{
                "area": 100,
                "bbox": [10, 20, 30, 40],
                "category_id": 7,
                "track_id": 3,
            }]

    fake_pkg = types.ModuleType("pycocotools")
    fake_coco_mod = types.ModuleType("pycocotools.coco")
    fake_coco_mod.COCO = FakeCOCO
    monkeypatch.setitem(sys.modules, "pycocotools", fake_pkg)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", fake_coco_mod)

    ds = JSONDataParse(data_type="train")
    ds.parse(str(ann_path))

    assert isinstance(ds.coco, FakeCOCO)
    assert ds.coco.filepath == ann_path
    assert ds.ids == [1]
    assert ds.class_ids == [7]
    assert ds.x["coco"] is ds.coco
    assert ds.y == [gt_file]
    res, img_info, file_name = ds.annotations[0]
    np.testing.assert_array_equal(res, np.array([[10, 20, 40, 60, 0, 3]]))
    assert img_info == (480, 640, 0, 1, "000001.jpg")
    assert file_name == "000001.jpg"


def test_json_parse_missing_pycocotools_raises_module_not_found(
    tmp_path, monkeypatch
):
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    monkeypatch.setitem(sys.modules, "pycocotools.coco", None)

    ann_path = tmp_path / "annotations" / "ann.json"
    ann_path.parent.mkdir(parents=True)
    ann_path.write_text("{}", encoding="utf-8")

    ds = JSONDataParse(data_type="train")
    with pytest.raises(ModuleNotFoundError):
        ds.parse(str(ann_path))
