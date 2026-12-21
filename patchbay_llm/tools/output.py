"""Bounded text previews and optional byte-for-byte output capture."""

from pathlib import Path
from typing import BinaryIO


class Output:
    """Keep a fixed-size head and tail, optionally retaining the complete stream."""

    def __init__(self, limit: int, path: Path | None) -> None:
        self.path = path
        self.total = 0
        self._half = limit // 2
        self._head = bytearray()
        self._tail = bytearray()
        self._file: BinaryIO | None = None
        self._spill_failed = False

    def append(self, data: bytes) -> bytes:
        """Capture output and return just the portion to stream live."""
        remaining = max(0, self._half - len(self._head))
        prefix = data[:remaining]
        self._head.extend(prefix)
        if len(data) > len(prefix):
            if len(data) - len(prefix) >= self._half:
                self._tail[:] = data[-self._half :]
            else:
                self._tail.extend(data[len(prefix) :])
                del self._tail[: max(0, len(self._tail) - self._half)]
        self.total += len(data)
        if self.path is not None:
            try:
                if self._file is None:
                    self._file = self.path.open("xb", buffering=0)
                view = memoryview(data)
                while view:
                    count = self._file.write(view)
                    if not count:
                        raise OSError("Short write to tool output file")
                    view = view[count:]
            except OSError:
                self._spill_failed = True
                self.path = None
                self.close()
        return prefix

    def preview(self, since: int = 0) -> str:
        """Render retained bytes at or after a byte offset, with omissions noted."""
        return self.preview_bytes(since).decode(errors="replace")

    def preview_bytes(self, since: int = 0) -> bytes:
        """Keep output byte-faithful for ACP display terminals."""
        head = self._head[since:]
        tail_start = self.total - len(self._tail)
        tail = self._tail[max(0, since - tail_start) :]
        omitted = max(0, tail_start - max(since, len(self._head)))
        if not omitted:
            return bytes(head + tail)
        if self.path is not None:
            location = f"full output at {self.path}"
        elif self._spill_failed:
            location = "could not save full output"
        else:
            location = "not stored"
        note = f"\n[… {omitted} bytes omitted; {location}]\n"
        return bytes(head) + note.encode() + bytes(tail)

    def close(self) -> None:
        """Close the writer; the owning session retains the file."""
        if self._file is not None:
            self._file.close()
            self._file = None
