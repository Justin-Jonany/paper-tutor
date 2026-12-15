#!/usr/bin/env python3
"""Freeze the goldens: write a sha256 manifest, or verify it with --check.

    python3 -I freeze.py [--dir DIR]           write DIR/MANIFEST.sha256
    python3 -I freeze.py [--dir DIR] --check   verify; exit 1 on any change

DIR defaults to ./data next to this script. Every file in DIR (any
extension) is covered, except .DS_Store (Finder creates it on its own), which is
ignored. Writing refuses to overwrite an existing manifest without --force, and
both modes refuse a manifest that is a symlink. --check fails on a new, missing
or modified file, on a directory or symlink in DIR, and unless all five papers'
<id>.json are present. Any later change to a golden must be a deliberate
re-freeze, logged in the commit message.
"""
import argparse
import hashlib
import importlib.util
import os
import sys

MANIFEST = "MANIFEST.sha256"
IGNORED = {MANIFEST, ".DS_Store"}


def required_papers():
    """The five paper ids a complete freeze must hold (single source: validate.SPLITS)."""
    here = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location("validate", os.path.join(here, "validate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return sorted(mod.SPLITS)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def current(d):
    """{name: sha256} for every file in d (any extension). Returns (hashes, non_files)."""
    out, bad = {}, []
    for n in sorted(os.listdir(d)):
        if n in IGNORED:
            continue
        p = os.path.join(d, n)
        if os.path.islink(p) or not os.path.isfile(p):
            bad.append(n)
        else:
            out[n] = sha(p)
    return out, bad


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
    ap.add_argument("--force", action="store_true", help="overwrite an existing manifest (a deliberate re-freeze)")
    a = ap.parse_args(argv)
    if not os.path.isdir(a.dir):
        print("ERROR: no such directory %s" % a.dir)
        return 2
    now, nonfiles = current(a.dir)
    mpath = os.path.join(a.dir, MANIFEST)
    if os.path.islink(mpath):
        # writing would follow the link out of DIR, and --check would read whatever it points at
        print("ERROR %s: manifest is a symlink" % MANIFEST)
        return 1
    for n in nonfiles:
        print("ERROR %s: not a regular file (directory or symlink); remove it" % n)
    if nonfiles:
        return 1
    if not a.check:
        if os.path.exists(mpath) and not a.force:
            print("ERROR: %s already exists; refusing to overwrite. Re-freeze deliberately with --force "
                  "and log why in the commit message." % mpath)
            return 2
        if not now:
            print("ERROR: no files in %s" % a.dir)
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
    for pid in required_papers():
        if pid + ".json" not in now:
            print("ERROR %s.json: required paper is missing from %s" % (pid, a.dir))
            bad += 1
        elif pid + ".json" not in frozen:
            print("ERROR %s.json: required paper is not in the manifest" % pid)
            bad += 1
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
