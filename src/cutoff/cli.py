"""cutoff build [--check] | register [--check] | status | send | collect | notes | analyze"""

from __future__ import annotations

import argparse

from . import analysis, batches, build, registration
from .design import MODELS


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="cutoff", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the evidence files, prompts and design tables")
    b.add_argument("--check", action="store_true", help="rebuild in memory and compare with design/")
    r = sub.add_parser("register", help="write prereg/SHA256SUMS, the list to stamp")
    r.add_argument("--check", action="store_true", help="check every file against the stamped list")
    sub.add_parser("status", help="how many answers have passed, and what they cost")
    s = sub.add_parser("send", help="send a model's next contexts as one batch")
    s.add_argument("model", choices=MODELS)
    s.add_argument("--cap", type=float, required=True, help="dollars that all of this study may cost on the model's provider, even if every reply runs to its limit")
    s.add_argument("--organization", required=True, help="the organization the API key must belong to")
    s.add_argument("--limit", type=int, help="send at most this many")
    c = sub.add_parser("collect", help="collect a model's finished batches")
    c.add_argument("model", choices=MODELS)
    c.add_argument("--accept", metavar="BATCH", help="take this batch though its results do not add up, and hold what we cannot read")
    sub.add_parser("notes", help="print each note a passed answer left, once every context is closed")
    sub.add_parser("analyze", help="run the registered analysis, once every context is closed")
    a = p.parse_args(argv)
    if a.command == "build":
        made = build.build_all()
        lines = build.check(made) if a.check else build.write(made)
        for line in lines or ["the build matches design/"]:
            print(line)
        if made["skipped"]:
            print(f"skipped without their private sources: {', '.join(made['skipped'])}")
        return int(a.check and bool(lines))
    if a.command == "register" and a.check:
        registration.check()
        print("every registered file matches the stamped list")
    elif a.command == "register":
        print(registration.write())
    elif a.command == "status":
        print("\n".join(batches.status()))
    elif a.command == "send":
        print(batches.send(a.model, a.cap, a.organization, a.limit))
    elif a.command == "collect":
        print("\n".join(batches.collect(a.model, a.accept)) or f"{a.model}: nothing to collect")
    elif a.command == "notes":
        print("\n".join(f"{c}: {said}" for c, said in batches.notes().items()) or "no answer left a note")
    else:
        print(analysis.run())
    return 0
