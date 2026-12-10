"""Verify all archived files against the archive's SHA-256 manifest."""

import argparse
import hashlib
from pathlib import Path


def verify(root):
    manifest = root / "SHA256SUMS"
    expected = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or name in expected:
            raise ValueError(f"Invalid or duplicate manifest path: {name}")
        expected[name] = digest

    problems = []
    seen = set()
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            problems.append(f"Symbolic link: {name}")
        elif path.is_file() and path != manifest:
            seen.add(name)
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if name not in expected:
                problems.append(f"Unlisted file: {name}")
            elif digest != expected[name]:
                problems.append(f"SHA-256 mismatch: {name}")
    problems.extend(f"Missing file: {name}" for name in sorted(expected.keys() - seen))
    for problem in problems:
        print(problem)
    print(f"Checked {len(seen)} files against {len(expected)} entries. Problems: {len(problems)}.")
    return bool(problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=Path("experiment_archive"))
    args = parser.parse_args()
    raise SystemExit(verify(args.archive.resolve()))


if __name__ == "__main__":
    main()
