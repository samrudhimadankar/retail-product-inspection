"""Atomic, lock-protected updates for the separate Dataset V2 CSV manifests."""
import csv
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def manifest_lock(path):
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as handle:
        handle.seek(0)
        if handle.read(1) == b"":
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows_atomic(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty Dataset V2 manifest.")
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_manual_review(path, submitted_rows, manual_fields):
    with manifest_lock(path):
        current = read_rows(path)
        by_id = {row["image_id"]: row for row in current}
        for submitted in submitted_rows:
            target = by_id.get(submitted["image_id"])
            if target is None:
                raise ValueError(f"Image was removed from manifest: {submitted['image_id']}")
            for field in manual_fields:
                target[field] = submitted[field]
        write_rows_atomic(path, current)


def merge_ai_suggestions(path, suggestions, ai_fields):
    with manifest_lock(path):
        current = read_rows(path)
        by_id = {row["image_id"]: row for row in current}
        changed = 0
        for proposal in suggestions:
            target = by_id.get(proposal["image_id"])
            if target is None or target["review_status"] != "pending":
                continue
            if target["suggested_severity"]:
                # Preserve the stored model decision and refresh only its explanation.
                if "ai_explanation" in ai_fields:
                    target["ai_explanation"] = proposal["ai_explanation"]
                    changed += 1
                continue
            for field in ai_fields:
                target[field] = proposal[field]
            changed += 1
        if changed:
            write_rows_atomic(path, current)
    return changed
