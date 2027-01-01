"""The registration: a list of every file that fixes the study, and an OpenTimestamps proof of that list.

`write` makes `prereg/SHA256SUMS`. `check` passes only when the list names exactly the files below, each file
still matches it, and OpenTimestamps' own library reads the proof as one for that list, with a calendar's receipt
or a Bitcoin attestation in it. Whether those are genuine, and how old, is for `ots verify prereg/SHA256SUMS.ots`.
"""

from __future__ import annotations

import hashlib

from . import paths

FILES = ("README.md", "pyproject.toml", "uv.lock", "briefs/*.md", "design/*.*", "scripts/*.py", "src/cutoff/*.py", "tests/*.py")


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines() -> list[str]:
    names = sorted({str(p.relative_to(paths.ROOT)) for pattern in FILES for p in paths.ROOT.glob(pattern)})
    return [f"{_digest(paths.ROOT / n)}  {n}" for n in names]


def write() -> str:
    paths.PREREG.mkdir(exist_ok=True)
    (paths.PREREG / "SHA256SUMS").write_text("\n".join(lines()) + "\n")
    return f"wrote {paths.PREREG / 'SHA256SUMS'}: stamp it with `ots stamp`"


def stamps(proof: bytes, digest: str) -> int:
    """How many receipts and attestations a proof of this digest holds: 0 when it is no such proof."""
    from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
    from opentimestamps.core.serialize import BytesDeserializationContext, DeserializationError
    from opentimestamps.core.timestamp import DetachedTimestampFile

    try:
        read = DetachedTimestampFile.deserialize(BytesDeserializationContext(proof))
    except (DeserializationError, ValueError):
        return 0
    known = [a for _, a in read.timestamp.all_attestations() if isinstance(a, (BitcoinBlockHeaderAttestation, PendingAttestation))]
    return len(known) if read.file_digest.hex() == digest else 0


def check() -> None:
    sums, proof = paths.PREREG / "SHA256SUMS", paths.PREREG / "SHA256SUMS.ots"
    if not sums.exists() or not proof.exists():
        raise SystemExit("the design is not registered: prereg/SHA256SUMS or its .ots proof is missing")
    changed = set(sums.read_text().splitlines()) ^ set(lines())
    if changed:
        names = sorted({line.split("  ", 1)[-1] for line in changed})
        raise SystemExit(f"these files differ from the registered list: {', '.join(names)}")
    if not stamps(proof.read_bytes(), _digest(sums)):
        raise SystemExit("prereg/SHA256SUMS.ots is not a timestamp of prereg/SHA256SUMS")
