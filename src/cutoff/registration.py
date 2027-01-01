"""The registration: a list of every file that fixes the study, and an OpenTimestamps proof of that list.

`write` makes `prereg/SHA256SUMS`. `check` passes only when the list names exactly the files below, each file
still matches it, and the proof was made for that list. It does not ask a calendar or Bitcoin how old the
proof is: `ots verify prereg/SHA256SUMS.ots` does.
"""

from __future__ import annotations

import hashlib

from . import paths

FILES = ("README.md", "pyproject.toml", "uv.lock", "briefs/*.md", "design/*.*", "scripts/*.py", "src/cutoff/*.py", "tests/*.py")
# An OpenTimestamps proof of a file opens with this header, the code for SHA-256 and the file's digest.
PROOF_HEADER = b"\x00OpenTimestamps\x00\x00Proof\x00\xbf\x89\xe2\xe8\x84\xe8\x92\x94\x01\x08"


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines() -> list[str]:
    names = sorted({str(p.relative_to(paths.ROOT)) for pattern in FILES for p in paths.ROOT.glob(pattern)})
    return [f"{_digest(paths.ROOT / n)}  {n}" for n in names]


def write() -> str:
    paths.PREREG.mkdir(exist_ok=True)
    (paths.PREREG / "SHA256SUMS").write_text("\n".join(lines()) + "\n")
    return f"wrote {paths.PREREG / 'SHA256SUMS'}: stamp it with `ots stamp`"


def check() -> None:
    sums, proof = paths.PREREG / "SHA256SUMS", paths.PREREG / "SHA256SUMS.ots"
    if not sums.exists() or not proof.exists():
        raise SystemExit("the design is not registered: prereg/SHA256SUMS or its .ots proof is missing")
    changed = set(sums.read_text().splitlines()) ^ set(lines())
    if changed:
        names = sorted({line.split("  ", 1)[-1] for line in changed})
        raise SystemExit(f"these files differ from the registered list: {', '.join(names)}")
    if not proof.read_bytes().startswith(PROOF_HEADER + bytes.fromhex(_digest(sums))):
        raise SystemExit("prereg/SHA256SUMS.ots is not a proof of prereg/SHA256SUMS")
