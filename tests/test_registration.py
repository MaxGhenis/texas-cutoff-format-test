from __future__ import annotations

import hashlib

import pytest
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation, UnknownAttestation
from opentimestamps.core.op import OpSHA256
from opentimestamps.core.serialize import BytesSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile, Timestamp

from cutoff import paths, registration

PENDING = PendingAttestation("https://mock.example/" + "a" * 106)  # a MOCK calendar whose address takes 127 bytes
BITCOIN = BitcoinBlockHeaderAttestation(900_000)


def proof(*attestations, digest: str | None = None) -> bytes:
    """A MOCK proof of the list as it stands, or of another digest."""
    digest = digest or hashlib.sha256((paths.PREREG / "SHA256SUMS").read_bytes()).hexdigest()
    stamp = Timestamp(bytes.fromhex(digest))
    stamp.attestations |= set(attestations)
    out = BytesSerializationContext()
    DetachedTimestampFile(OpSHA256(), stamp).serialize(out)
    return out.getbytes()


def save(data: bytes) -> None:
    (paths.PREREG / "SHA256SUMS.ots").write_bytes(data)


@pytest.mark.parametrize("attestations", [(PENDING,), (BITCOIN,), (PENDING, BITCOIN)])
def test_a_complete_list_with_its_own_proof_passes(attestations):
    registration.write()
    save(proof(*attestations))
    registration.check()
    names = [x.split("  ")[1] for x in registration.lines()]
    for needed in ("README.md", "uv.lock", "briefs/alone.md", "design/prompts.csv", "src/cutoff/analysis.py", "tests/mock.py", "scripts/make_briefs.py"):
        assert needed in names


@pytest.mark.parametrize("change", [lambda s: "", lambda s: s.split("\n", 1)[1], lambda s: s + "0" * 64 + "  MOCK\n", lambda s: s.replace(s[0], "0" if s[0] != "0" else "1", 1)])
def test_an_empty_short_long_or_changed_list_fails_even_with_its_own_proof(change):
    registration.write()
    path = paths.PREREG / "SHA256SUMS"
    path.write_text(change(path.read_text()))
    save(proof(PENDING))
    with pytest.raises(SystemExit, match="differ from the registered list"):
        registration.check()


def test_a_missing_damaged_empty_or_foreign_proof_fails():
    registration.write()
    with pytest.raises(SystemExit, match="not registered"):
        registration.check()
    whole = proof(PENDING)
    assert len(whole) > 200
    bad = [whole[:n] for n in range(len(whole))] + [whole + b"MOCK", proof(PENDING, digest="ab" * 32), proof(UnknownAttestation(b"MOCKMOCK", b"MOCK"))]
    for data in bad:
        save(data)
        with pytest.raises(SystemExit, match="not a timestamp of"):
            registration.check()


def test_real_proofs_are_read():
    real = paths.PUBLIC_TEXAS / "prereg"
    if not real.exists():
        pytest.skip("the public Texas repository is not on this machine")
    found = sorted(real.glob("*/SHA256SUMS.ots"))
    assert found
    for path in found:
        assert registration.stamps(path.read_bytes(), hashlib.sha256(path.with_suffix("").read_bytes()).hexdigest())
