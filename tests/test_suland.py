import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd
import pytest

from minespot.data.remotezip import LocalZip, RemoteZip
from minespot.data.suland import frame_index, index_gaps, index_suland


def _coco(images, annotations):
    cats = [{"id": 0, "name": "butterfly"}, {"id": 1, "name": "starfish"}]
    return json.dumps({"images": images, "annotations": annotations, "categories": cats})


@pytest.fixture
def labels_zip(tmp_path):
    path = tmp_path / "labels.zip"
    train = _coco(
        [{"id": 1, "file_name": "images/ITA-v1/ITA-v1-0.jpg", "width": 1440, "height": 1920},
         {"id": 2, "file_name": "images/ITA-v1/ITA-v1-1.jpg", "width": 1440, "height": 1920}],
        [{"id": 1, "image_id": 1, "category_id": 0, "bbox": [100.0, 200.0, 50.0, 20.0]}])
    usa = _coco(
        [{"id": 1, "file_name": "images/US1/00001.jpg", "width": 1440, "height": 1920}],
        [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10.0, 20.0, 30.0, 40.0]}])
    empty = _coco([], [])
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("SULAND_v2/data-iid/annotations/instances_train.json", train)
        z.writestr("SULAND_v2/data-iid/annotations/instances_val.json", empty)
        z.writestr("SULAND_v2/data-iid/annotations/instances_test.json", empty)
        z.writestr("SULAND_v2/data-ood/annotations/instances_val.json", usa)
    return path


def test_index_suland_from_coco(labels_zip):
    frames, items = index_suland(labels_zip)
    assert set(frames.split) == {"train", "usa"}
    row = frames[frames.frame_id == "SULAND_images/data-iid/train/images/ITA-v1/ITA-v1-0.jpg"].iloc[0]
    assert (row.video, row["index"], row.width, row.height) == ("ITA-v1", 0, 1440, 1920)
    box = items[items.frame_id == row.frame_id].iloc[0]
    assert (box.x1, box.y1, box.x2, box.y2) == (100.0, 200.0, 150.0, 220.0)
    assert (box.cx, box.cy, box.category) == (125.0, 210.0, "PFM-1")
    us = items[items.frame_id.str.contains("data-ood")].iloc[0]
    assert us.category == "PMA-2"
    assert frames[frames.split == "usa"].iloc[0].frame_id == "SULAND_images/data-ood/val/images/US1/00001.jpg"


def test_frame_index_both_styles():
    assert frame_index("ITA-v1-12.jpg") == 12
    assert frame_index("images/US3/00012.jpg") == 12
    with pytest.raises(ValueError):
        frame_index("ITA-v1.jpg.txt")


def test_index_gaps_reports_missing():
    frames = pd.DataFrame({"video": ["a"] * 4 + ["b"] * 2, "index": [0, 1, 3, 5, 1, 2]})
    gaps = index_gaps(frames).set_index("video")
    assert gaps.loc["a", "missing"] == 2
    assert gaps.loc["b", "missing"] == 0


class _RangeHandler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):  # noqa: N802
        data = self.payload
        rng = self.headers.get("Range")
        if rng:
            start, end = rng.split("=")[1].split("-")
            if start == "":
                start, end = len(data) - int(end), len(data) - 1
            else:
                start, end = int(start), int(end) if end else len(data) - 1
            end = min(end, len(data) - 1)
            body = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            body = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def test_local_and_remote_zip_same_bytes(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/one.txt", b"hello " * 1000)
        z.writestr("a/two.bin", bytes(range(256)) * 50)
    path = tmp_path / "x.zip"
    path.write_bytes(buf.getvalue())
    _RangeHandler.payload = buf.getvalue()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        remote = RemoteZip(f"http://127.0.0.1:{server.server_address[1]}/x.zip", block_size=1024)
        local = LocalZip(path)
        assert sorted(remote.names()) == sorted(local.names()) == ["a/one.txt", "a/two.bin"]
        for name in local.names():
            assert remote.read(name) == local.read(name)
    finally:
        server.shutdown()
