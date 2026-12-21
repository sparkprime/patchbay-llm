"""Bounded reads (including media) and optimistic, unique text replacements."""

import os
import re
import stat
from bisect import bisect_left
from difflib import get_close_matches, unified_diff
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, AsyncGenerator, Mapping

from patchbay_llm.events import Media
from patchbay_llm.infer_engine.request import Tool
from patchbay_llm.tools import Chunk, EditDiff, ToolContext, ToolDef, ToolFailed

_PAGE_BYTES = 14 * 1024
_PAGE_LINES = 2000
_FILE_LIMIT = 8 * 1024 * 1024
_CHARACTERS = str.maketrans("‘’‚‛“”„‟‐‑‒–—―−\u00a0\u202f", "''''\"\"\"\"-------  ")


def _path(ctx: ToolContext, name: str) -> Path:
    path = (ctx.cwd / name).resolve()
    if not stat.S_ISREG(path.stat().st_mode):
        raise ToolFailed(f"Expected a regular file: {path}")
    return path


def _mime(head: bytes) -> str | None:
    for magic, mime in (
        (b"\x89PNG\r\n\x1a\n", "image/png"),
        (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"),
        (b"GIF89a", "image/gif"),
        (b"%PDF-", "application/pdf"),
    ):
        if head.startswith(magic):
            return mime
    return "image/webp" if head.startswith(b"RIFF") and head[8:12] == b"WEBP" else None


async def _read(
    args: Mapping[str, Any], ctx: ToolContext
) -> AsyncGenerator[Chunk, None]:
    requested_offset, requested_limit = args.get("offset"), args.get("limit")
    offset = 1 if requested_offset is None else int(requested_offset)
    limit = _PAGE_LINES if requested_limit is None else int(requested_limit)
    if offset < 1 or not 1 <= limit <= _PAGE_LINES:
        raise ToolFailed(
            f"Use a positive offset and a line limit between 1 and {_PAGE_LINES}."
        )
    try:
        path = _path(ctx, args["path"])
        with path.open("rb") as source:
            head = source.read(16)
            source.seek(0)
            mime = _mime(head)
            if mime:
                if offset != 1 or args.get("limit") is not None:
                    raise ToolFailed("Line bounds apply to text files only.")
                data = source.read(_FILE_LIMIT + 1)
                if len(data) > _FILE_LIMIT:
                    raise ToolFailed("Media exceeds the 8 MiB attachment limit.")
                yield Media(mime, data)
                return
            remaining = _PAGE_BYTES
            line = 1
            while raw := source.readline(_PAGE_BYTES + 1):
                if b"\0" in raw:
                    raise ToolFailed("Unsupported binary file.")
                if line >= offset:
                    numbered = f"{line}: ".encode() + raw
                    if len(numbered) > remaining or line >= offset + limit:
                        if line == offset and len(numbered) > remaining:
                            yield numbered[: remaining - 200].decode(errors="ignore")
                            yield f"\n[Line {line} truncated; use Bash for the rest.]\n"
                            line += 1
                        yield f"[Next offset: {line}]\n"
                        break
                    yield numbered.decode()
                    remaining -= len(numbered)
                while not raw.endswith(b"\n") and len(raw) == _PAGE_BYTES + 1:
                    raw = source.readline(_PAGE_BYTES + 1)
                line += 1
            else:
                yield "\n[End of file]\n"
    except UnicodeDecodeError as exc:
        raise ToolFailed("Unsupported binary file or non-UTF-8 text.") from exc
    except OSError as exc:
        raise ToolFailed(str(exc)) from exc


def _occurrences(text: str, old: str) -> list[tuple[int, int]]:
    first = text.find(old)
    if first == -1:
        return []
    second = text.find(old, first + 1)
    matches = [(first, first + len(old))]
    if second != -1:
        matches.append((second, second + len(old)))
    return matches


def _find(view: str, old: str) -> list[tuple[int, int]]:
    exact = _occurrences(view, old)
    if exact:
        return exact
    normal = view.translate(_CHARACTERS)
    search = old.translate(_CHARACTERS)
    equivalent = _occurrences(normal, search)
    if equivalent:
        return equivalent
    if not search.strip():
        return []
    # OpenCode's looser fallback is whole-line matching, with trailing spaces ignored.
    lines = search.removesuffix("\n").split("\n")
    pattern = "[ \\t]*\n".join(re.escape(line.rstrip(" \t")) for line in lines)
    ending = r"[ \t]*\n" if search.endswith("\n") else r"[ \t]*(?=\n|\Z)"
    matches: list[tuple[int, int]] = []
    for match in re.finditer("^(?=(" + pattern + ending + "))", normal, re.MULTILINE):
        matches.append(match.span(1))
        if len(matches) == 2:
            break
    return matches


def _replace(source: str, old: str, new: str) -> str:
    crlf = [
        match.start() - index
        for index, match in enumerate(re.finditer(r"\r\n", source))
    ]
    view = source.replace("\r\n", "\n")
    old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
    if not old or old == new:
        raise ToolFailed("oldString must be nonempty and differ from newString.")
    matches = _find(view, old)
    if len(matches) > 1:
        raise ToolFailed(
            "oldString matches more than once; include more surrounding context."
        )
    if not matches:
        if len(new) >= 20 and new in view:
            raise ToolFailed(
                "oldString did not match; the edit may already be applied."
            )
        lines = view.split("\n")
        first = old.split("\n", 1)[0]
        near = (
            get_close_matches(first[:240], (line[:240] for line in lines), n=1)
            if first.strip()
            else []
        )
        if near:
            number = next(
                i for i, line in enumerate(lines, 1) if line.startswith(near[0])
            )
            raise ToolFailed(
                f"oldString did not match. Nearest line: {number}: {near[0]}"
            )
        raise ToolFailed(
            "oldString did not match; reread the file before trying again."
        )
    start, end = matches[0]
    start += bisect_left(crlf, start)
    end += bisect_left(crlf, end)
    region = source[start:end]
    endings = re.findall(r"\r?\n", region)
    preferred = endings[0] if endings else "\r\n" if crlf else "\n"
    parts = new.split("\n")
    replacement = (
        "".join(
            part + (endings[i] if i < len(endings) else preferred)
            for i, part in enumerate(parts[:-1])
        )
        + parts[-1]
    )
    if replacement == region:
        raise ToolFailed("The replacement would leave the file unchanged.")
    return source[:start] + replacement + source[end:]


def _diff(path: Path, text: str, replacement: str) -> str:
    # Git's quoted paths use octal escapes for non-ASCII and control bytes.
    raw_path = os.fsencode(path)
    escaped = "".join(
        chr(byte) if 32 <= byte < 127 and byte not in b'"\\' else f"\\{byte:03o}"
        for byte in raw_path
    )
    label = (
        f'"{escaped}"' if escaped.encode() != raw_path or " " in escaped else escaped
    )
    lines = unified_diff(
        StringIO(text).readlines(),
        StringIO(replacement).readlines(),
        fromfile=label,
        tofile=label,
    )
    heading = f"diff --git {label} {label}\n"
    return heading + "".join(
        line if line.endswith("\n") else f"{line}\n\\ No newline at end of file\n"
        for line in lines
    )


def _edit_file(path: Path, old: str, new: str) -> EditDiff:
    with path.open("rb") as original:
        before = original.read(_FILE_LIMIT + 1)
        mode = stat.S_IMODE(os.fstat(original.fileno()).st_mode)
    if len(before) > _FILE_LIMIT or b"\0" in before:
        raise ToolFailed("Expected a UTF-8 text file no larger than 8 MiB.")
    text = before.decode()
    replacement = _replace(text, old, new)
    patch = _diff(path, text, replacement)
    temp: Path | None = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
            temp = Path(sink.name)
            sink.write(replacement.encode())
            os.fchmod(sink.fileno(), mode)
        with path.open("rb") as current:
            if current.read(len(before) + 1) != before:
                raise ToolFailed(
                    "File changed during the edit; reread it before trying again."
                )
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return EditDiff(path, patch)


async def _edit(
    args: Mapping[str, Any], ctx: ToolContext
) -> AsyncGenerator[Chunk, None]:
    try:
        ctx.diff = _edit_file(
            _path(ctx, args["path"]), args["oldString"], args["newString"]
        )
    except UnicodeDecodeError as exc:
        raise ToolFailed("Expected a UTF-8 text file.") from exc
    except OSError as exc:
        raise ToolFailed(str(exc)) from exc
    yield ctx.diff.patch


READ = ToolDef(
    Tool(
        "read",
        "Read numbered UTF-8 text, or attach an image or PDF. Use offset and limit to page text.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["path"],
        },
    ),
    _read,
    kind="read",
)

EDIT = ToolDef(
    Tool(
        "edit",
        "Replace one unique substring of an existing text file.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "oldString": {"type": "string"},
                "newString": {"type": "string"},
            },
            "required": ["path", "oldString", "newString"],
        },
    ),
    _edit,
    kind="edit",
)
