"""Independent audit gate for the Top-Journal CC-BY Figure Corpus."""
from __future__ import annotations

import json
import os
import sys
import tarfile
from collections import Counter
from pathlib import Path

import pandas as pd

from .license_guard import ALLOWED_SPDX, caption_has_third_party_restriction

ROOT = Path(__file__).resolve().parents[1]
JSONL_PATH = ROOT / "registry" / "figures_metadata.jsonl"
PARQUET_PATH = ROOT / "registry" / "figures_metadata.parquet"
SHARDS_DIR = Path(os.environ.get("TOPJOURNAL_CACHE_DIR", str(ROOT / ".raw_cache"))) / "shards"


def run_audit(check_local_shards: bool = True) -> int:
    errors = []
    if not JSONL_PATH.exists() or not PARQUET_PATH.exists():
        print("FAIL: registry/figures_metadata.{jsonl,parquet} missing.")
        return 1

    records = [json.loads(line) for line in JSONL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.read_parquet(PARQUET_PATH)
    if len(records) != len(df):
        errors.append(f"Row count mismatch: jsonl={len(records)} vs parquet={len(df)}")

    # 1. License compliance + zero third-party caption restrictions
    bad_lic = [r["figure_id"] for r in records if r.get("license_spdx") not in ALLOWED_SPDX]
    if bad_lic:
        errors.append(f"Non-allowlisted licenses detected ({len(bad_lic)}): {bad_lic[:5]}")
    third_party = [r["figure_id"] for r in records if caption_has_third_party_restriction(r.get("caption"))]
    if third_party:
        errors.append(f"Caption third-party license restriction detected ({len(third_party)}): {third_party[:5]}")

    # 2. Uniqueness
    ids = [r["figure_id"] for r in records]
    if len(ids) != len(set(ids)):
        errors.append(f"Duplicate figure_id count: {len(ids) - len(set(ids))}")
    hashes = [r["dhash_64"] for r in records]
    if len(hashes) != len(set(hashes)):
        errors.append(f"Exact duplicate dhash_64 count: {len(hashes) - len(set(hashes))}")

    # 3. Quality bounds
    small = [r["figure_id"] for r in records if max(r["width"], r["height"]) < 550 or min(r["width"], r["height"]) < 280]
    if small:
        errors.append(f"Below-min-resolution figures: {len(small)}")
    short_cap = [r["figure_id"] for r in records if len(r.get("caption", "")) < 20]
    if short_cap:
        errors.append(f"Missing/too-short captions: {len(short_cap)}")

    # 4. Shard integrity (if local shards still present before cleanup)
    if check_local_shards and SHARDS_DIR.exists():
        expected_by_shard = Counter(r["shard_name"] for r in records)
        for shard_name, exp_cnt in expected_by_shard.items():
            sp = SHARDS_DIR / shard_name
            if not sp.exists():
                errors.append(f"Missing shard archive: {shard_name}")
                continue
            with tarfile.open(sp, "r:gz") as tar:
                members = [m for m in tar.getmembers() if m.isfile()]
            if len(members) != exp_cnt:
                errors.append(f"Shard {shard_name}: tar members={len(members)} != metadata={exp_cnt}")

    print("=== TOP-JOURNAL CC-BY CORPUS AUDIT ===")
    print(f"Total verified figures : {len(records)}")
    print(f"Unique articles (DOI)  : {len({r['doi'] for r in records})}")
    print(f"Licenses               : {dict(Counter(r['license_spdx'] for r in records))}")
    print("By discipline:")
    for d, c in sorted(Counter(r["discipline"] for r in records).items()):
        print(f"  - {d:24s}: {c}")
    print("Top journals:")
    for j, c in Counter(r["journal"] for r in records).most_common(25):
        print(f"  - {j:44s}: {c}")

    if errors:
        print("\nAUDIT FAILED:")
        for e in errors:
            print("  *", e)
        return 1

    print("\nAUDIT PASSED: 0 errors.")
    return 0


if __name__ == "__main__":
    check_shards = "--no-local-shards" not in sys.argv
    raise SystemExit(run_audit(check_local_shards=check_shards))
