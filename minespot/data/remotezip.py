"""Read single files from a zip archive, local or on a web server, without unpacking it.

``RemoteZip`` reads only the bytes it needs through HTTP range requests, so a few frames of
SULAND's 16.7 GB image archive can be read without downloading it (the approach P5 used).
``LocalZip`` gives the same two methods for an archive on disk.
"""
import io
import urllib.request
import zipfile
from collections import OrderedDict
from pathlib import Path


class _HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests, with a small cache of blocks."""

    def __init__(self, url, block_size=4 << 20, cache_blocks=8, timeout=60):
        self.url = url
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.timeout = timeout
        self.pos = 0
        self._cache = OrderedDict()
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_range = resp.headers.get("Content-Range")
            if not content_range:
                raise OSError(f"server ignored the range request for {url}")
            self.size = int(content_range.rsplit("/", 1)[1])
            self.final_url = resp.geturl()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def _fetch(self, start, end):
        for url in (self.final_url, self.url):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError:
                if url == self.url:
                    raise
        raise OSError("unreachable")

    def _block(self, index):
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        start = index * self.block_size
        end = min(start + self.block_size, self.size) - 1
        data = self._fetch(start, end)
        self._cache[index] = data
        if len(self._cache) > self.cache_blocks:
            self._cache.popitem(last=False)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            index, offset = divmod(self.pos, self.block_size)
            block = self._block(index)
            chunk = block[offset:offset + n]
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


class RemoteZip:
    """A zip archive on a web server that supports range requests."""

    def __init__(self, url, block_size=4 << 20, cache_blocks=8):
        self._file = _HttpRangeFile(url, block_size=block_size, cache_blocks=cache_blocks)
        self._zip = zipfile.ZipFile(self._file)

    def names(self):
        return [i.filename for i in self._zip.infolist() if not i.is_dir()]

    def read(self, name) -> bytes:
        return self._zip.read(name)


class LocalZip:
    """A zip archive on disk, with the same methods as ``RemoteZip``."""

    def __init__(self, path):
        self._zip = zipfile.ZipFile(Path(path))

    def names(self):
        return [i.filename for i in self._zip.infolist() if not i.is_dir()]

    def read(self, name) -> bytes:
        return self._zip.read(name)
