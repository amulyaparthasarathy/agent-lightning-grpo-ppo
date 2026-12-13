"""Rebuild the frozen final panel from the two hash-verified released Calc-X files."""

import argparse
import json
from pathlib import Path

from companion.prepare_calculator import MEMBERS
from experiment.matched_contract import digest, file_hash
from experiment.matched_holdout import audit_rows, normalized, overlaps
from experiment.prepare_data import read_rows, select_subsets

VERSION = "calculator-final-v1"
MANIFEST = Path(__file__).with_name("calculator-final-v1.json")
LEGACY = Path(__file__).resolve().parents[1] / "experiment/matched_data_lock.json"


def prepare(directory):
    if any(file_hash(directory / name) != checksum for name, checksum in MEMBERS.items()):
        raise ValueError("Released Calc-X input hash differs")
    training, _ = read_rows(directory / "train.parquet", "train")
    candidates, _ = read_rows(directory / "test.parquet", "heldout")
    legacy, _ = select_subsets(training, candidates, 329)
    lock = json.loads(LEGACY.read_text())["files"]
    for name in ("train_main.parquet", "eval_main.parquet"):
        rows = legacy[name]
        if [row["case_id"] for row in rows] != lock[name]["case_ids"]:
            raise ValueError(f"Historical panel differs: {name}")

    training = legacy["train_main.parquet"]
    development = legacy["eval_main.parquet"] + legacy["eval_smoke.parquet"]
    prior = training + development
    blocked = {row["case_id"] for row in prior}
    previous = [(row["case_id"], normalized(row["question"])) for row in prior]
    seen = {question for _, question in previous}
    selected, rejected = [], {}
    for row in sorted(candidates, key=lambda row: digest([VERSION, row["case_id"]])):
        cid, question = row["case_id"], normalized(row["question"])
        if cid in blocked or question in seen:
            rejected[cid] = "prior ID or normalized text"
            continue
        match = next((other for other, text in previous if overlaps(question, text)), None)
        if match is not None:
            rejected[cid] = f"template or similarity >= 0.90 with {match}"
            continue
        selected.append({**row, "split": VERSION})
        previous.append((cid, question))
        seen.add(question)
        if len(selected) == 256:
            break
    if len(selected) < 256:
        raise ValueError(f"Only {len(selected)} eligible cases after exclusions; review panel design")
    audit = audit_rows(training, development, selected)
    if audit["near_duplicate_pairs"]:
        raise ValueError("Independent panel audit found overlaps")
    manifest = {
        "version": VERSION,
        "source_archive": "https://drive.google.com/uc?id=1FQMyKLLd6hP9dw9rfZn1EZOWNvKaDsqw",
        "release_members": MEMBERS,
        "source_test_rows": len(candidates),
        "excluded_prior_counts": {"training": len(training), "development": len(development)},
        "case_ids": [r["case_id"] for r in selected],
        "rows_sha256": digest(selected),
        "selection": "Ascending SHA256 of canonical JSON [version, case ID]; first 256 eligible",
        "exclusion_rule": "Prior IDs, casefolded whitespace-normalized text, numeric substitution template, "
        "or SequenceMatcher(autojunk=False) ratio >= 0.90 against prior and selected cases",
        "excluded_before_cutoff": rejected,
        "audit": audit,
    }
    return manifest, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("released_inputs", type=Path, help="output of companion.prepare_calculator")
    parser.add_argument("output", type=Path, help="private controller rows with verifier references")
    args = parser.parse_args()
    manifest, rows = prepare(args.released_inputs)
    if manifest != json.loads(MANIFEST.read_text()):
        raise ValueError("Panel reconstruction differs from the reviewed commitments")
    with args.output.open("x") as f:
        json.dump(rows, f)
    print(f"Verified {len(rows)} final cases, {manifest['rows_sha256']}")


if __name__ == "__main__":
    main()
