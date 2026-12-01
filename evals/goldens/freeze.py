#!/usr/bin/env python3
"""Freeze the goldens: write a sha256 manifest, or verify it with --check.

    python3 -I freeze.py [--dir DIR]           write DIR/MANIFEST.sha256
    python3 -I freeze.py [--dir DIR] --check   verify; exit 1 on any change

DIR defaults to ./data next to this script. Every *.json in DIR is covered;
a new, missing or modified file fails --check. Any later change to a golden
must be a deliberate re-freeze, logged in the commit message.
"""
import argparse
import hashlib
import os
import sys

MANIFEST = "MANIFEST.sha256"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current(d):
    return {n: sha(os.path.join(d, n)) for n in sorted(os.listdir(d)) if n.endswith(".json")}


def read_manifest(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            digest, sep, name = line.partition("  ")
            if not sep or len(digest) != 64:
                raise ValueError("%s line %d is malformed" % (MANIFEST, ln))
            out[name] = digest
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.dir):
        print("ERROR: no such directory %s" % a.dir)
        return 2
    now = current(a.dir)
    mpath = os.path.join(a.dir, MANIFEST)
    if not a.check:
        if not now:
            print("ERROR: no *.json files in %s" % a.dir)
            return 2
        with open(mpath, "w", encoding="utf-8") as f:
            for n, d in now.items():
                f.write("%s  %s\n" % (d, n))
        print("froze %d file(s) -> %s" % (len(now), mpath))
        return 0
    try:
        frozen = read_manifest(mpath)
    except (OSError, ValueError) as e:
        print("ERROR: cannot read manifest: %s" % e)
        return 2
    bad = 0
    for n in sorted(set(frozen) | set(now)):
        if n not in now:
            print("ERROR %s: in manifest but missing on disk" % n)
        elif n not in frozen:
            print("ERROR %s: not in manifest (new file)" % n)
        elif frozen[n] != now[n]:
            print("ERROR %s: sha256 changed" % n)
        else:
            continue
        bad += 1
    print("%d file(s) checked, %d problem(s)" % (len(set(frozen) | set(now)), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
