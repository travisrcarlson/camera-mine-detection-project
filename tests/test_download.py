"""Downloads that retry a passing failure, and SULAND's archive read from a cached copy first."""
import hashlib
import io
import urllib.error

import pytest

from minespot import pipeline


class _Resp(io.BytesIO):
    """A stand-in for urlopen's response: a context manager with read() and a status."""

    def __init__(self, data, status=200):
        super().__init__(data)
        self.status = status


class _Drop(_Resp):
    """Serves its first two bytes, then the connection drops."""

    def read(self, n=-1):
        if self.tell() >= 2:
            raise ConnectionResetError("dropped")
        return super().read(2)


def _fake_urlopen(monkeypatch, answers):
    """Each call takes the next answer: an exception is raised, a response is returned. Returns the Range
    header of every call."""
    ranges = []

    def urlopen(req, timeout):
        ranges.append(req.headers.get("Range"))
        a = answers[len(ranges) - 1]
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(pipeline.urllib.request, "urlopen", urlopen)
    return ranges


def _http(code):
    return urllib.error.HTTPError("https://example.invalid/x", code, "error", {}, None)


def test_download_retries_a_passing_failure(tmp_path, monkeypatch):
    ranges = _fake_urlopen(monkeypatch, [_http(502), urllib.error.URLError("timed out"), _Resp(b"abc")])
    f = pipeline.download("https://example.invalid/x", tmp_path / "x.bin", size=3, waits=(0, 0, 0))
    assert f.read_bytes() == b"abc" and len(ranges) == 3


def test_download_resumes_after_a_dropped_connection(tmp_path, monkeypatch):
    ranges = _fake_urlopen(monkeypatch, [_Drop(b"abcdef"), _Resp(b"cdef", status=206)])
    f = pipeline.download("https://example.invalid/x", tmp_path / "x.bin", size=6, waits=(0,))
    assert f.read_bytes() == b"abcdef" and ranges == [None, "bytes=2-"]


def test_download_gives_up_after_its_waits(tmp_path, monkeypatch):
    ranges = _fake_urlopen(monkeypatch, [_http(503)] * 3)
    with pytest.raises(urllib.error.HTTPError):
        pipeline.download("https://example.invalid/x", tmp_path / "x.bin", size=3, waits=(0, 0))
    assert len(ranges) == 3


def test_download_does_not_retry_a_missing_file(tmp_path, monkeypatch):
    ranges = _fake_urlopen(monkeypatch, [_http(404), _Resp(b"abc")])
    with pytest.raises(urllib.error.HTTPError):
        pipeline.download("https://example.invalid/x", tmp_path / "x.bin", size=3, waits=(0, 0))
    assert len(ranges) == 1


def _small_suland(monkeypatch, data=b"abc"):
    monkeypatch.setattr(pipeline, "SULAND_IMAGES_BYTES", len(data))
    monkeypatch.setattr(pipeline, "SULAND_IMAGES_SHA256", hashlib.sha256(data).hexdigest())


def test_suland_images_come_from_the_cache_first(tmp_path, monkeypatch):
    _small_suland(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "SULAND_images.zip").write_bytes(b"abc")
    ranges = _fake_urlopen(monkeypatch, [])
    f = pipeline.ensure_suland_images(tmp_path / "data", cache=cache)
    assert f == tmp_path / "data" / "suland" / "SULAND_images.zip" and f.read_bytes() == b"abc" and ranges == []


def test_a_cached_copy_that_fails_its_check_is_downloaded_again(tmp_path, monkeypatch):
    _small_suland(monkeypatch)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "SULAND_images.zip").write_bytes(b"xyz")                 # the right size, the wrong checksum
    ranges = _fake_urlopen(monkeypatch, [_Resp(b"abc")])
    f = pipeline.ensure_suland_images(tmp_path / "data", cache=cache)
    assert f.read_bytes() == b"abc" and len(ranges) == 1


def test_suland_images_download_without_a_cache(tmp_path, monkeypatch):
    _small_suland(monkeypatch)
    monkeypatch.delenv("MINESPOT_CACHE", raising=False)
    monkeypatch.setattr(pipeline, "DRIVE_BASE", tmp_path / "no-drive")
    ranges = _fake_urlopen(monkeypatch, [_Resp(b"abc")])
    assert pipeline.ensure_suland_images(tmp_path / "data").read_bytes() == b"abc" and len(ranges) == 1


def test_default_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("MINESPOT_CACHE", raising=False)
    monkeypatch.setattr(pipeline, "DRIVE_BASE", tmp_path / "no-drive")
    assert pipeline.default_cache() is None
    monkeypatch.setattr(pipeline, "DRIVE_BASE", tmp_path)                # Drive mounted
    assert pipeline.default_cache() == tmp_path / "cache"
    monkeypatch.setenv("MINESPOT_CACHE", str(tmp_path / "elsewhere"))
    assert pipeline.default_cache() == tmp_path / "elsewhere"
