"""DirectStorage Archive (DSAR v3.1) LZ4 reader and multi-file storage manager."""

from __future__ import annotations

import bisect
import struct
import threading
from collections import OrderedDict
from pathlib import Path

from hfw_toolkit.config import ToolkitConfig

try:
    import cramjam as _cramjam
except ImportError:
    _cramjam = None

try:
    import lz4.block as _lz4_block
except ImportError:
    _lz4_block = None


def _lz4_block_decompress_py(src: bytes, uncompressed_size: int) -> bytes:
    """Pure-Python LZ4 raw block decompressor fallback (used only if neither cramjam nor lz4 is installed)."""
    out = bytearray(uncompressed_size)
    ip = 0
    op = 0
    n = len(src)
    while ip < n:
        token = src[ip]
        ip += 1
        lit_len = token >> 4
        if lit_len == 15:
            while ip < n:
                b = src[ip]
                ip += 1
                lit_len += b
                if b != 255:
                    break
        if lit_len:
            out[op : op + lit_len] = src[ip : ip + lit_len]
            ip += lit_len
            op += lit_len
        if ip >= n:
            break
        offset = src[ip] | (src[ip + 1] << 8)
        ip += 2
        if offset == 0 or offset > op:
            raise IOError(f"Corrupt LZ4 block match offset {offset} at output position {op}")
        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while ip < n:
                b = src[ip]
                ip += 1
                match_len += b
                if b != 255:
                    break
        mpos = op - offset
        if offset >= match_len:
            out[op : op + match_len] = out[mpos : mpos + match_len]
            op += match_len
        else:
            for _ in range(match_len):
                out[op] = out[mpos]
                op += 1
                mpos += 1
    return bytes(out[:op])


if _cramjam is not None:
    LZ4_BACKEND = "cramjam"

    def decompress_lz4_block(comp: bytes, uncompressed_size: int) -> bytes:
        buf = bytearray(uncompressed_size)
        written = _cramjam.lz4.decompress_block_into(comp, buf)
        return bytes(buf[:written]) if written != uncompressed_size else bytes(buf)
elif _lz4_block is not None:
    LZ4_BACKEND = "lz4"

    def decompress_lz4_block(comp: bytes, uncompressed_size: int) -> bytes:
        return _lz4_block.decompress(comp, uncompressed_size=uncompressed_size)
else:
    LZ4_BACKEND = "pure-python"

    def decompress_lz4_block(comp: bytes, uncompressed_size: int) -> bytes:
        return _lz4_block_decompress_py(comp, uncompressed_size)

DSAR_MAGIC = b"DSAR"
CHUNK_STRUCT = struct.Struct("<QQIIB7x")
HEADER_STRUCT = struct.Struct("<4sHHIIQQ")


class BinaryStorageFile:
    """Random-access read-only file backed by either a DSAR v3.1 LZ4 archive or a raw file."""

    def __init__(self, path: Path, cache_chunks: int = 32) -> None:
        self.path = path
        self._fp = open(path, "rb")
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_limit = cache_chunks

        magic = self._fp.read(4)
        self.is_dsar = magic == DSAR_MAGIC
        self.chunks: list[tuple[int, int, int, int, int]] = []
        self.offsets: list[int] = []

        if self.is_dsar:
            self._fp.seek(0)
            _, vmaj, vmin, chunk_count, _first_off, total_size, _pad = HEADER_STRUCT.unpack(
                self._fp.read(HEADER_STRUCT.size)
            )
            if vmaj != 3 and vmin != 1:
                self._fp.close()
                raise IOError(f"Unsupported DSAR version {vmaj}.{vmin} in {path}")
            self.size = total_size
            raw_table = self._fp.read(chunk_count * CHUNK_STRUCT.size)
            chunks = []
            offsets = []
            unpack_from = CHUNK_STRUCT.unpack_from
            for i in range(chunk_count):
                off, coff, sz, csz, ctype = unpack_from(raw_table, i * 32)
                chunks.append((off, coff, sz, csz, ctype))
                offsets.append(off)
            self.chunks = chunks
            self.offsets = offsets
        else:
            self._fp.seek(0, 2)
            self.size = self._fp.tell()

    def _read_chunk(self, idx: int) -> bytes:
        cached = self._cache.get(idx)
        if cached is not None:
            self._cache.move_to_end(idx)
            return cached
        _off, coff, sz, csz, ctype = self.chunks[idx]
        self._fp.seek(coff)
        comp = self._fp.read(csz)
        if ctype == 0 or (csz == sz and ctype == 0):
            data = comp
        else:
            data = decompress_lz4_block(comp, sz)
        self._cache[idx] = data
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)
        return data

    def read(self, offset: int, length: int) -> bytes:
        if length == 0:
            return b""
        with self._lock:
            if not self.is_dsar:
                self._fp.seek(offset)
                return self._fp.read(length)

            idx = bisect.bisect_right(self.offsets, offset) - 1
            if idx < 0:
                raise EOFError(f"Offset {offset} before first chunk in {self.path}")
            off, _coff, sz, _csz, _ctype = self.chunks[idx]
            rel = offset - off
            if rel + length <= sz:
                # Fast path: single chunk
                chunk_data = self._read_chunk(idx)
                return chunk_data[rel : rel + length]

            out = bytearray(length)
            written = 0
            pos = offset
            rem = length
            while rem > 0:
                idx = bisect.bisect_right(self.offsets, pos) - 1
                off, _coff, sz, _csz, _ctype = self.chunks[idx]
                rel = pos - off
                take = min(sz - rel, rem)
                if take <= 0:
                    raise EOFError(f"Truncated DSAR read at {pos} in {self.path}")
                chunk_data = self._read_chunk(idx)
                out[written : written + take] = chunk_data[rel : rel + take]
                written += take
                pos += take
                rem -= take
            return bytes(out)

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            if not self._fp.closed:
                self._fp.close()


class StreamingStorage:
    """Manages lazy mounting and cached random-access reads across all HFW package files."""

    def __init__(self, config: ToolkitConfig) -> None:
        self.config = config
        self._files: dict[str, BinaryStorageFile] = {}
        self._lock = threading.Lock()

    def get(self, device_path: str) -> BinaryStorageFile:
        with self._lock:
            sf = self._files.get(device_path)
            if sf is not None:
                return sf
        fs_path = self.config.resolve_device_path(device_path)
        if not fs_path.exists():
            raise FileNotFoundError(f"Decima package file not found: {fs_path} (from {device_path})")
        sf = BinaryStorageFile(fs_path)
        with self._lock:
            existing = self._files.get(device_path)
            if existing is not None:
                sf.close()
                return existing
            self._files[device_path] = sf
            return sf

    def read(self, device_path: str, offset: int, length: int) -> bytes:
        return self.get(device_path).read(offset, length)

    def close(self) -> None:
        with self._lock:
            for sf in self._files.values():
                sf.close()
            self._files.clear()
