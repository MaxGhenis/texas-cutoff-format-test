"""The stamped registration and the checks against it.

`prereg/registration/SHA256SUMS` lists a SHA-256 for every registered file (`scope`), and
`SHA256SUMS.ots` timestamps that list. `write_list` writes the list once, from the files as they
stand. Dispatch refuses to send a context while any stimulus file differs from the list (`problems`).
The analysis and the replicate rule run either way, but they list every registered file that changed
since the stamp and every file added to the registered folders, with the deviation records under
`prereg/` that name it (`changes`), so a changed rule can't run unseen. A record names a change when
it holds the file's path and the first twelve characters of its new SHA-256 (or, for a file that is
gone, the path and the word "removed"), so a record for one change does not cover the next.

The local check parses the whole OpenTimestamps proof, needs a calendar's pending receipt or a Bitcoin
attestation in it, and compares its SHA-256 to the list (`stamped_digest`). A pending attestation
counts as a calendar's receipt only when its URI is an https address with a host (`_receipt`). A file
that does not parse as a proof of a SHA-256 gets one fixed problem (`NO_PROOF`), and a proof of a
SHA-256 that holds neither a receipt nor a Bitcoin attestation gets another (`NO_ATTESTATION`). The
report names each Bitcoin block and counts the calendars' receipts and the attestations that count
for nothing: a pending one without an https address and a host, or one of any other kind
(`attestations`). The check contacts no calendar and reads no Bitcoin block: calendar and Bitcoin
verification are separate.

A caller that has read a registered file already (`cutoff analyze` reads `design/contexts.csv` and
`design/reference.json`) hands `changes` the SHA-256 of the bytes it read, and `changes` judges the
file by those bytes without reading it again, so its report describes the bytes the caller used.

Before the stamp the repository holds neither the list nor its proof, and `changes` reports that as no
fault. Once a public table shows that a context went out (`dispatched`), a missing list is a fault,
since dispatch sends nothing without the list and its proof.
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
from urllib.parse import urlsplit

from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation
from opentimestamps.core.op import OpSHA256
from opentimestamps.core.serialize import BytesDeserializationContext, DeserializationError
from opentimestamps.core.timestamp import DetachedTimestampFile

from . import paths

REGISTRATION = paths.ROOT / "prereg" / "registration"
# What the registration covers: the README, the briefs, the design tables, the planning table, the
# code, the tests and the environment. `design/replicates.json` comes after the stamp, from the rule.
SCOPE = ("README.md", "pyproject.toml", "uv.lock", "outputs/power.md", ".github/workflows/ci.yml", "briefs/", "design/",
         "src/", "scripts/", "tests/")  # fmt: skip
AFTER_THE_STAMP = ("design/replicates.json",)
# What a dispatch needs unchanged since the stamp: the stimulus and the tables that name it.
STIMULUS = ("briefs/grid.md", "briefs/alone.md", "briefs/told.md", "design/prompts.csv", "design/contexts.csv",
            "design/files.json", "design/sandbox.json")  # fmt: skip
NO_LIST = "no registration: prereg/registration/SHA256SUMS is missing"
SENT_WITHOUT_A_LIST = "outputs/ lists contexts that went out, and dispatch sends none without the list and its proof"
NO_PROOF = "SHA256SUMS.ots does not read as an OpenTimestamps proof of a SHA-256"
NO_ATTESTATION = "SHA256SUMS.ots holds neither a calendar's receipt at an https address with a host nor a Bitcoin attestation"


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tracked() -> list[str] | None:
    """The files git tracks under the repository's root, or None where git cannot say (no checkout)."""
    if not (paths.ROOT / ".git").exists():
        return None
    try:
        proc = subprocess.Popen(["git", "-C", str(paths.ROOT), "ls-files", "-z"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        out, _ = proc.communicate(timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return [name for name in out.decode().split("\0") if name] if proc.returncode == 0 else None


def scope() -> list[str]:
    """The registered files, by path from the repository's root: every file git tracks under `SCOPE`
    (a folder at any depth, or a named file), so a stray file an editor or the system left beside them
    never enters the list. Without a git checkout it reads the disk and skips hidden and cache files."""
    names = _tracked()
    if names is None:
        names = [p.relative_to(paths.ROOT).as_posix() for p in paths.ROOT.rglob("*") if p.is_file()]
        names = [n for n in names if not any(part.startswith(".") or part == "__pycache__" for part in n.split("/")[:-1])
                 and not n.split("/")[-1].startswith(".") and not n.endswith(".pyc")] + [
                     n for n in (".github/workflows/ci.yml",) if (paths.ROOT / n).is_file()]  # fmt: skip
    found = {n for n in names if any(n == s or (s.endswith("/") and n.startswith(s)) for s in SCOPE) and (paths.ROOT / n).is_file()}
    return sorted(found - set(AFTER_THE_STAMP))


def _proof() -> DetachedTimestampFile | None:
    """The OpenTimestamps proof, parsed to its last byte, or None when it is missing or does not parse."""
    try:
        data = (REGISTRATION / "SHA256SUMS.ots").read_bytes()
        return DetachedTimestampFile.deserialize(BytesDeserializationContext(data))
    except (OSError, ValueError, DeserializationError):
        return None


def _receipt(attestation) -> bool:
    """Whether an attestation reads as a calendar's pending receipt: a pending attestation whose URI is
    an https address with a host. One with an empty URI or a bare word names no calendar to ask."""
    if not isinstance(attestation, PendingAttestation):
        return False
    try:
        uri = urlsplit(attestation.uri)
    except ValueError:
        return False
    return uri.scheme == "https" and bool(uri.hostname)


def _held(proof: DetachedTimestampFile) -> dict:
    found = [attestation for _, attestation in proof.timestamp.all_attestations()]
    bitcoin = [a for a in found if isinstance(a, BitcoinBlockHeaderAttestation)]
    pending = sum(_receipt(a) for a in found)
    return {"pending": pending, "bitcoin": sorted({a.height for a in bitcoin}), "other": len(found) - pending - len(bitcoin)}


def attestations() -> dict | None:
    """What the proof holds: how many calendars' pending receipts, the Bitcoin blocks that attest it, and
    how many other attestations, which count for nothing. None when the proof does not parse."""
    proof = _proof()
    return None if proof is None else _held(proof)


def _sha256_proof() -> DetachedTimestampFile | None:
    """The proof when it parses as a proof of a SHA-256, else None."""
    proof = _proof()
    return proof if proof is not None and isinstance(proof.file_hash_op, OpSHA256) else None


def _attested(proof: DetachedTimestampFile) -> bool:
    held = _held(proof)
    return bool(held["pending"] or held["bitcoin"])


def stamped_digest() -> str | None:
    """The digest in a well-formed SHA-256 proof with a calendar or Bitcoin attestation."""
    proof = _sha256_proof()
    return proof.file_digest.hex() if proof is not None and _attested(proof) else None


def stamp_problems() -> list[str]:
    """Why the list and its proof do not stand together (empty when they do)."""
    if not (REGISTRATION / "SHA256SUMS").exists():
        return [NO_LIST]
    if not (REGISTRATION / "SHA256SUMS.ots").exists():
        return ["the registration has no OpenTimestamps stamp (SHA256SUMS.ots)"]
    proof = _sha256_proof()
    if proof is None:
        return [NO_PROOF]
    if not _attested(proof):
        return [NO_ATTESTATION]
    digest = proof.file_digest.hex()
    if digest != sha(REGISTRATION / "SHA256SUMS"):
        return ["SHA256SUMS differs from the list its OpenTimestamps proof stamps"]
    return []


def write_list() -> list[str]:
    """Write SHA256SUMS over `scope()`, in `shasum -a 256` format. It writes once: a list that exists
    stands, and a change after it needs a deviation record."""
    target = REGISTRATION / "SHA256SUMS"
    if target.exists():
        raise SystemExit("prereg/registration/SHA256SUMS exists already; record a change as a dated deviation")
    files = scope()
    missing = [rel for rel in STIMULUS if rel not in files]
    if missing:
        raise SystemExit(f"stimulus files are missing: {missing}")
    REGISTRATION.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(f"{sha(paths.ROOT / rel)}  {rel}\n" for rel in files))
    return files


def manifest() -> dict[str, str]:
    """The list as {path: digest}. A line that does not read as a digest and a path gets the key
    `unreadable line N`, which no file matches, so every check reports it."""
    out = {}
    for n, line in enumerate((REGISTRATION / "SHA256SUMS").read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].strip()] = parts[0]
        else:
            out[f"unreadable line {n}"] = ""
    return out


def _state(rel: str, digest: str, held: str | None = None) -> str | None:
    """Whether a listed file is missing or changed, judged by `held`, the SHA-256 of the bytes a caller
    read already, when it gives one."""
    if held is not None:
        return "changed" if held != digest else None
    p = paths.ROOT / rel
    if not p.is_file():
        return "missing"
    return "changed" if sha(p) != digest else None


def problems(names=None) -> list[str]:
    """Why a dispatch may not run: no stamped list, or a stimulus file that differs from it."""
    names = STIMULUS if names is None else names
    if not (REGISTRATION / "SHA256SUMS").exists():
        return [NO_LIST]
    out = stamp_problems()
    listed = manifest()
    for rel in names:
        if rel not in listed:
            out.append(f"{rel} is not in the registration")
        elif state := _state(rel, listed[rel]):
            out.append(f"{rel} {'is missing' if state == 'missing' else 'changed since the registration'}")
    return out


def deviation_records() -> list:
    """Dated deviation records: the Markdown files directly under prereg/."""
    folder = REGISTRATION.parent
    return sorted(folder.glob("*.md")) if folder.is_dir() else []


def dispatched() -> bool:
    """Whether a public table shows that a study context went out: `outputs/attempts.csv` or
    `outputs/answers.csv` holds a row under its header. Dry runs enter neither table."""
    for name in ("attempts.csv", "answers.csv"):
        path = paths.OUTPUTS / name
        if path.is_file():
            with path.open(newline="") as f:
                if sum(1 for row in csv.reader(f) if row) > 1:
                    return True
    return False


def changes(sent: bool | None = None, read: dict[str, str] | None = None) -> dict:
    """Every registered file that differs from the stamped list, with the deviation records naming it.
    `sent` says whether any context went out, for a caller that has read the public tables already;
    without it, `dispatched` reads them. `read` gives, by path from the root, the SHA-256 of each file
    the caller has read already: such a file is judged by those bytes and never read again."""
    read = read or {}
    if not (REGISTRATION / "SHA256SUMS").exists():
        # A proof without its list means someone removed the list: that is a change, not a clean slate.
        # So does a context that went out, since dispatch sends none without the list and its proof.
        orphan = (REGISTRATION / "SHA256SUMS.ots").exists()
        problems = stamp_problems() if orphan else []
        if dispatched() if sent is None else sent:
            problems.append(SENT_WITHOUT_A_LIST)
        return {"registered": False, "stamped": False, "stamp_problems": problems, "changed": []}
    records = [(p, p.read_text(errors="replace")) for p in deviation_records()]
    listed = manifest()
    found = {rel: _state(rel, digest, read.get(rel)) for rel, digest in listed.items()}
    found.update({rel: "unlisted" for rel in scope() if rel not in listed})  # added after the stamp
    changed = []
    for rel, state in sorted(found.items()):
        if state is None:
            continue
        # A record covers this change when it names the file and its present hash (or, for a file that
        # is gone, the file alone).
        mark = "removed" if state == "missing" else (read.get(rel) or sha(paths.ROOT / rel))[:12]
        named_in = [f"prereg/{p.name}" for p, text in records if rel in text and mark in text]
        changed.append({"file": rel, "state": state, "deviations": named_in})
    problems = stamp_problems()
    return {"registered": True, "stamped": not problems, "stamp_problems": problems, "attestations": attestations(),
            "changed": changed}  # fmt: skip


def unrecorded(ch: dict) -> list[str]:
    """What stands against the registration with no deviation record: each changed file that no record
    covers, and any fault in the list or its proof (which no record can cover)."""
    return [c["file"] for c in ch["changed"] if not c["deviations"]] + list(ch.get("stamp_problems", []))


def describe(ch: dict) -> list[str]:
    """Lines for a report or a terminal."""
    if not ch["registered"]:
        problems = ch.get("stamp_problems") or []
        found = "the proof stands without its list" if NO_LIST in problems else "none found"
        sent = f", though {SENT_WITHOUT_A_LIST}" if SENT_WITHOUT_A_LIST in problems else ""
        return [f"Registration: {found} (prereg/registration/SHA256SUMS is missing){sent}."]
    held = ch.get("attestations") or {}
    pending = held.get("pending") or 0
    receipts = "a calendar's pending receipt" if pending <= 1 else f"{pending} pending calendar receipts"
    if ch["stamped"] and (blocks := held.get("bitcoin")):
        # The report names each kind the proof holds, and every block.
        several = len(blocks) > 1
        holds = (f"Bitcoin attestations at blocks {', '.join(map(str, blocks[:-1]))} and {blocks[-1]}" if several else
                 f"a Bitcoin attestation at block {blocks[0]}")  # fmt: skip
        checked = "each" if several else "it"
        if pending:
            holds, checked = f"{holds} and {receipts}", f"{'each' if several else 'the'} Bitcoin attestation"
        lines = [f"Registration: the list matches its OpenTimestamps proof, which holds {holds} (checked offline; "
                 f"`ots verify` checks {checked} against {'its' if several else 'that'} block's Merkle root)."]  # fmt: skip
    elif ch["stamped"]:
        # A pending receipt carries no date, and this check asks no calendar: only a Bitcoin attestation dates the list.
        lines = [f"Registration: the list matches its OpenTimestamps proof, which holds only {receipts}, with no Bitcoin "
                 "attestation yet, so nothing in the proof dates the list yet (checked offline; no calendar asked)."]  # fmt: skip
    else:
        lines = ["Registration: NOT STAMPED: " + "; ".join(ch.get("stamp_problems") or ["no proof"]) + "."]
    if other := held.get("other"):
        lines.append(f"The proof also holds {other} attestation{'s' if other != 1 else ''} that count{'s' if other == 1 else ''} "
                     "for nothing: neither a Bitcoin attestation nor a calendar's receipt at an https address with a host.")  # fmt: skip
    if not ch["changed"]:
        return lines + ["Every registered file matches the list, and the list covers every registered file."]
    n = len(ch["changed"])
    lines.append(f"{n} registered file{'s differ' if n != 1 else ' differs'} from the list:")
    for c in ch["changed"]:
        where = ", ".join(c["deviations"]) if c["deviations"] else "NO DEVIATION RECORD NAMES IT"
        lines.append(f"- `{c['file']}` ({c['state']}): {where}")
    return lines
