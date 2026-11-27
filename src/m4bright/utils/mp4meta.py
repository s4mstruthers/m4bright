"""Add iTunes metadata atoms that ffmpeg's MP4 muxer cannot write.

ffmpeg *reads* every iTunes tag, but its muxer only *writes* a fixed list.
Real audiobooks commonly carry tags outside that list:

* sort-order atoms (``sonm``, ``soar``, ``soaa``, ``soal``, ``soco``), which
  Apple Books uses to sort "The Diary of a CEO" under D, and
* "freeform" atoms (``----:com.apple.iTunes:NAME``) written by tools such as
  Audible converters, for example ``PUBLISHER``, ``LANGUAGE`` or ``SUBTITLE``.

This module appends those atoms to an MP4 file in place, so the enhanced book
keeps every tag of the original.

How the patch stays safe
------------------------
An MP4 file is a sequence of *boxes* (``[size:u32][type:4 bytes][payload]``).
The audio lives in ``mdat``; the index, including the metadata tree
``moov/udta/meta/ilst``, lives in ``moov``. Sample tables in ``moov`` refer to
audio by absolute file offset, so moving ``mdat`` would require rewriting
those offsets. We avoid that entirely by only patching files whose ``moov`` is
the **last** box (ffmpeg's layout without ``+faststart``): growing ``moov``
then moves nothing else in the file. Only the sizes of the boxes on the path
``moov → udta → meta → ilst`` change.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

#: ffmpeg tag key -> native iTunes atom for tags ffmpeg reads but won't write.
NATIVE_ATOMS: dict[str, bytes] = {
    "sort_name": b"sonm",
    "sort_artist": b"soar",
    "sort_album_artist": b"soaa",
    "sort_album": b"soal",
    "sort_composer": b"soco",
    "sort_show": b"sosn",
}

#: The "mean" (namespace) of iTunes freeform atoms.
FREEFORM_MEAN = b"com.apple.iTunes"

#: The "data" atom type code for UTF-8 text.
_UTF8 = 1


class MP4PatchError(RuntimeError):
    """Raised when a file cannot be patched safely."""


def _box(kind: bytes, payload: bytes) -> bytes:
    """Encode a box: 32-bit big-endian size (header included), type, payload."""
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def _full_box(kind: bytes, payload: bytes) -> bytes:
    """Encode a "full box": a box whose payload starts with version + flags (0)."""
    return _box(kind, b"\x00\x00\x00\x00" + payload)


def _data_atom(text: str) -> bytes:
    """The ``data`` atom holding a UTF-8 string: type code, locale 0, bytes."""
    return _box(b"data", struct.pack(">II", _UTF8, 0) + text.encode("utf-8"))


def text_atom(key: str, value: str) -> bytes:
    """Build the ilst entry for one tag.

    Known sort keys become their native atom; anything else becomes a
    freeform ``----:com.apple.iTunes:<key>`` atom, which ffmpeg, Apple's
    frameworks and tag editors all read back under the same name.

    Args:
        key: ffmpeg tag name (case is preserved for freeform names).
        value: Tag text.

    Returns:
        The encoded atom.
    """
    native = NATIVE_ATOMS.get(key.lower())
    if native is not None:
        return _box(native, _data_atom(value))
    return _box(
        b"----",
        _full_box(b"mean", FREEFORM_MEAN) + _full_box(b"name", key.encode("utf-8")) + _data_atom(value),
    )


def _iter_boxes(buf: bytes, start: int, end: int):  # noqa: ANN202 - generator of tuples
    """Yield ``(type, box_start, payload_start, box_end)`` for boxes in ``buf[start:end]``."""
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", buf[pos:pos + 8])
        header = 8
        if size == 1:  # 64-bit "largesize" follows the type
            size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
            header = 16
        elif size == 0:  # box extends to the end of its container
            size = end - pos
        if size < header or pos + size > end:
            raise MP4PatchError(f"Corrupt box {kind!r} at offset {pos}")
        yield kind, pos, pos + header, pos + size
        pos += size


def _top_level_boxes(path: Path) -> list[tuple[bytes, int, int]]:
    """List ``(type, offset, size)`` of the top-level boxes without reading payloads."""
    boxes = []
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        pos = 0
        while pos < file_size:
            f.seek(pos)
            header = f.read(16)
            size, kind = struct.unpack(">I4s", header[:8])
            if size == 1:
                size = struct.unpack(">Q", header[8:16])[0]
            elif size == 0:
                size = file_size - pos
            if size < 8:
                raise MP4PatchError(f"Corrupt top-level box {kind!r} at offset {pos}")
            boxes.append((kind, pos, size))
            pos += size
    return boxes


def add_tags(path: Path, tags: dict[str, str]) -> None:
    """Append iTunes tag atoms to an MP4 file whose ``moov`` box is last.

    Args:
        path: The MP4/M4B file, modified in place.
        tags: ffmpeg tag name -> value to add. Empty values are skipped.

    Raises:
        MP4PatchError: If the file layout is not safe to patch (``moov`` not
            last, 64-bit box sizes on the metadata path, or no ``moov``).
    """
    entries = b"".join(text_atom(k, v) for k, v in tags.items() if v)
    if not entries:
        return

    boxes = _top_level_boxes(path)
    moovs = [b for b in boxes if b[0] == b"moov"]
    if not moovs:
        raise MP4PatchError("No moov box found")
    kind, moov_off, moov_size = moovs[0]
    if moov_off + moov_size != path.stat().st_size:
        raise MP4PatchError("moov is not the last box (file uses faststart); cannot patch safely")

    with open(path, "rb") as f:
        f.seek(moov_off)
        moov = bytearray(f.read(moov_size))

    # Walk moov -> udta -> meta -> ilst, recording each box on the path so its
    # size field can be increased afterwards. Missing boxes are created.
    path_offsets: list[int] = [0]  # offsets (within `moov`) of boxes to grow

    def find(kind: bytes, start: int, end: int) -> tuple[int, int, int] | None:
        for k, b0, p0, b1 in _iter_boxes(bytes(moov), start, end):
            if k == kind:
                if p0 - b0 != 8:
                    raise MP4PatchError(f"64-bit {kind!r} box is not supported")
                return b0, p0, b1
        return None

    insert_at: int
    payload: bytes
    udta = find(b"udta", 8, len(moov))
    if udta is None:
        insert_at, payload = len(moov), _box(b"udta", _meta_box(entries))
    else:
        path_offsets.append(udta[0])
        meta = find(b"meta", udta[1], udta[2])
        if meta is None:
            insert_at, payload = udta[2], _meta_box(entries)
        else:
            path_offsets.append(meta[0])
            # "meta" is a full box: skip 4 bytes of version/flags.
            ilst = find(b"ilst", meta[1] + 4, meta[2])
            if ilst is None:
                insert_at, payload = meta[2], _box(b"ilst", entries)
            else:
                path_offsets.append(ilst[0])
                insert_at, payload = ilst[2], entries

    moov[insert_at:insert_at] = payload
    for off in path_offsets:
        (size,) = struct.unpack(">I", moov[off:off + 4])
        if size + len(payload) > 0xFFFFFFFF:
            raise MP4PatchError("Metadata too large for a 32-bit box")
        moov[off:off + 4] = struct.pack(">I", size + len(payload))

    # Rewrite only the tail of the file (the moov box), then make sure the
    # data reaches the disk before reporting success.
    with open(path, "r+b") as f:
        f.seek(moov_off)
        f.write(moov)
        f.truncate()
        f.flush()
        os.fsync(f.fileno())


def _meta_box(ilst_entries: bytes) -> bytes:
    """Build a new ``meta`` box with the ``hdlr`` that iTunes metadata requires."""
    # hdlr: version/flags, pre_defined, handler type "mdir", reserved
    # manufacturer "appl", two zero reserved words, empty name.
    hdlr = _full_box(b"hdlr", b"\x00\x00\x00\x00" + b"mdir" + b"appl" + b"\x00" * 8 + b"\x00")
    return _full_box(b"meta", hdlr + _box(b"ilst", ilst_entries))
