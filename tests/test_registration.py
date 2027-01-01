from __future__ import annotations

import hashlib

import pytest

from cutoff import paths, registration


PENDING = b"MOCK" + registration.RECEIPTS[0] + b"\x04MOCK"
BITCOIN = b"MOCK" + registration.RECEIPTS[1] + b"\x03\xed\xbc\x3b"


def stamp(digest: str | None = None, receipt: bytes = PENDING) -> None:
    """A MOCK proof of the list as it stands, or of another digest."""
    digest = digest or hashlib.sha256((paths.PREREG / "SHA256SUMS").read_bytes()).hexdigest()
    (paths.PREREG / "SHA256SUMS.ots").write_bytes(registration.PROOF_HEADER + bytes.fromhex(digest) + receipt)


def test_a_complete_list_with_its_own_proof_passes():
    registration.write()
    stamp()
    registration.check()
    names = [x.split("  ")[1] for x in registration.lines()]
    for needed in ("README.md", "uv.lock", "briefs/alone.md", "design/prompts.csv", "src/cutoff/analysis.py", "tests/mock.py", "scripts/make_briefs.py"):
        assert needed in names


@pytest.mark.parametrize("change", [lambda s: "", lambda s: s.split("\n", 1)[1], lambda s: s + "0" * 64 + "  MOCK\n", lambda s: s.replace(s[0], "0" if s[0] != "0" else "1", 1)])
def test_an_empty_short_long_or_changed_list_fails_even_with_its_own_proof(change):
    registration.write()
    path = paths.PREREG / "SHA256SUMS"
    path.write_text(change(path.read_text()))
    stamp()
    with pytest.raises(SystemExit, match="differ from the registered list"):
        registration.check()


def test_a_missing_empty_or_foreign_proof_fails():
    registration.write()
    with pytest.raises(SystemExit, match="not registered"):
        registration.check()
    (paths.PREREG / "SHA256SUMS.ots").write_bytes(b"")
    with pytest.raises(SystemExit, match="not a proof"):
        registration.check()
    stamp("ab" * 32)
    with pytest.raises(SystemExit, match="not a proof"):
        registration.check()


@pytest.mark.parametrize("receipt", [b"", b"MOCK", PENDING[:-1], PENDING[:-5], BITCOIN[:-1], PENDING[:-5] + b"\x00"])
def test_a_proof_with_no_whole_receipt_fails(receipt):
    registration.write()
    stamp(receipt=receipt)
    with pytest.raises(SystemExit, match="no calendar's receipt"):
        registration.check()
    stamp(receipt=BITCOIN)
    registration.check()


def test_the_header_is_a_real_proofs():
    real = paths.PUBLIC_TEXAS / "prereg" / "2026-11-03-collected"
    if not real.exists():
        pytest.skip("the public Texas repository is not on this machine")
    digest = hashlib.sha256((real / "SHA256SUMS").read_bytes()).digest()
    assert (real / "SHA256SUMS.ots").read_bytes().startswith(registration.PROOF_HEADER + digest)
    assert registration._stamped((real / "SHA256SUMS.ots").read_bytes())
