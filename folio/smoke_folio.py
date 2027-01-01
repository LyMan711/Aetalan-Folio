"""Exercise the real Folio CLI with a synthetic dome and no external data.

Place next to h13_folio.py. Run python -B smoke_folio.py NEW_DIRECTORY
or add --core. Requires CPython 3.10+, NumPy and Pillow with TIFF support.
This selects a toy proposal automatically. Never do this on a real chart.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    return {p.relative_to(folder): sha(p) for p in folder.rglob("*") if p.is_file()}


def load(path):
    return json.loads(path.read_bytes())


def read_xyz(folder):
    planes = []
    for axis in "xyz":
        with Image.open(folder / (axis + ".tif")) as im:
            check(im.mode == "F" and im.size == (170, 170), "Invalid coordinate plane")
            planes.append(np.array(im))
    return np.stack(planes, axis=-1)


def fixture(root):
    # The same analytical dome as the included synthetic example, generated
    # here independently of the proposal, merge, and test modules.
    from h13_io import ALLOWED, ARRAY
    source, level = root / "source.tifxyz", root / "level0"
    source.mkdir()
    level.mkdir()
    (source / "meta.json").write_text(json.dumps(dict(ALLOWED, uuid="synthetic-dome"),
                                                 indent=2) + "\n", encoding="ascii", newline="\r\n")
    xyz = np.full((170, 170, 3), -1, dtype="<f4")
    r, c = np.indices((58, 58))
    xyz[56:114, 56:114] = np.stack((8 + 4*c, 8 + 4*r, 60 + 0*r), axis=-1)
    xyz[64, 82] = -1
    for name, plane in zip("xyz", xyz.transpose(2, 0, 1), strict=True):
        Image.fromarray(plane.copy()).save(source / (name + ".tif"))
    (level / ".zarray").write_text(json.dumps(ARRAY), encoding="ascii")
    z, y, x = np.ogrid[:128, :128, :128]
    for i in range(2):
        row = level / "0" / str(i)
        row.mkdir(parents=True)
        for j in range(2):
            radius = np.hypot(y + 128*i - 112, x + 128*j - 112)
            height = 60 + np.clip(0.35*(84-radius), 0, 11)
            data = np.clip(100 + 14*(z-height), 65, 145).astype(np.uint8)
            (row / str(j)).write_bytes(data.tobytes())
    return source, level, xyz


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_directory", type=Path)
    cli.add_argument("--core", action="store_true")
    args = cli.parse_args()
    app = Path(__file__).resolve().with_name("h13_folio.py")
    check(app.is_file(), "Place this script next to h13_folio.py")
    root = args.new_directory.absolute()
    check(".." not in root.parts, "Use a normalized path without parent components")
    root.mkdir()
    source, level, old = fixture(root)
    original = inventory(root)
    queue = root / "queue"
    trial = root / "edited.tifxyz"
    restored = root / "restored.tifxyz"
    reject = root / "should-not-exist.tifxyz"

    def run(*args, refuse=False):
        command = [sys.executable, "-B", "-X", "utf8", str(app), *map(str, args)]
        result = subprocess.run(command, cwd=root, capture_output=True, encoding="utf-8",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if refuse:
            check(result.returncode != 0 and "Stopped." in result.stderr and
                  not reject.exists(), "An invalid selection was accepted or failed unexpectedly")
            return
        check(result.returncode == 0, result.stderr)
        return json.loads(result.stdout)

    info = run("scan", source, level, queue, "--sections", "--rapid",
               *(["--core"] if args.core else []))
    manifest = load(queue / "manifest.json")
    check(info == manifest["info"] and info["count"] == 1, "Expected one review item")
    mode = "core" if args.core else "small"
    check(info["mode"] == mode and len(info["groups"]) == 4, "Unexpected scan mode")
    item, = manifest["items"]
    check(item["number"] == 1 and item["method"]["origin_votes"] == 4, "Unexpected votes")
    check(sha(queue / "index.html") == manifest["index"], "Review index mismatch")
    for name in ("proposal.json", "review.html", "slice.html"):
        check(sha(queue / "01" / name) == item["files"][name], "Review file mismatch")
    for page in (queue/"index.html",queue/"01"/"review.html",queue/"01"/"slice.html"):
        check(b"SYNTHETIC DEMO" in page.read_bytes(),"Missing synthetic label")
    record = inventory(queue)
    run("apply", source, queue, reject, "--only", 2, refuse=True)
    run("apply", source, queue, reject, "--only", 1, 1, refuse=True)
    applied = run("apply", source, queue, trial, "--only", 1)
    edited = read_xyz(trial)
    patch = load(queue / "01" / "proposal.json")["payload"]
    top, bottom, left, right = patch["box"]
    check(bottom-top == right-left == 113, "Unexpected crop")
    rows, cols = np.unravel_index(patch["ids"], (113, 113))
    selection = (rows + top, cols + left)
    expected = old.copy()
    check(np.array_equal(old[selection], patch["old"]), "Proposal source mismatch")
    expected[selection] = patch["new"]
    check(np.array_equal(expected, edited), "The applied changes differ from the proposal")
    moved = np.linalg.norm(edited.astype(float)-old, axis=2)
    holes = (old == -1).all(axis=2)
    check(np.array_equal(holes, (edited == -1).all(axis=2)), "Changed missing data")
    check(0 < (moved > 0).sum() == item["edited"] and 2 < moved.max() <= 22,
          "Unexpected edit count or displacement")
    receipt = load(trial / "meta.json")["review_receipt"]
    check(receipt["manifest"] == sha(queue / "manifest.json") and
          receipt["selection"] == applied["reviewed"] == [1], "Missing selection receipt")
    trial_record = inventory(trial)
    run("undo", source, queue, reject, "--only", 1, refuse=True)
    undone = run("undo", trial, queue, restored, "--only", 1)
    check(undone["surface_sha256"] == info["source"] and
          read_xyz(restored).tobytes() == old.tobytes() and
          (restored / "meta.json").read_bytes() == (source / "meta.json").read_bytes(),
          "Undo did not restore XYZ and the exact metadata")
    check(all(sha(root / name) == digest for name, digest in original.items()) and
          inventory(queue) == record and inventory(trial) == trial_record, "Modified an input")
    print(json.dumps(dict(result="PASS", synthetic=True, mode=mode, votes=4,
                          edited=item["edited"], refused=3, restored=True,
                          review="queue/index.html"), sort_keys=True))


if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    main()
