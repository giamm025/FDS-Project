"""Hash the current corpus and compare exact BOS-delimited train/validation spans."""

from collections import Counter
import hashlib
import json
import mmap
from pathlib import Path
import struct
from time import perf_counter

import modal


app = modal.App("miniple-adamw-corpus-audit")
volume = modal.Volume.from_name("miniple-storage", create_if_missing=False)
OUTPUT = Path(__file__).with_name("live_corpus_exposure_audit.json")

SHARDS = ("stage1_l2.bin", "decay_l2.bin", "decay_l3_qa.bin", "decay_l3_style.bin")
TRAIN_TARGETS = dict(zip(SHARDS, (1_499_955_200, 899_973_120, 299_991_040, 299_991_040), strict=True))
VALIDATION_TARGETS = 128 * 2048
FILES = ("metadata.json", "tokenizer.json", "val_l2.bin", *SHARDS)
EXPECTED = {
    "metadata.json": "72b2c7cd7bffdf2010194fbcd37c95e100f7d08161a4437647b57fbf3d88c12a",
    "tokenizer.json": "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272",
    "val_l2.bin": "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8",
    "stage1_l2.bin": "9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454",
    "decay_l2.bin": "138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007",
    "decay_l3_qa.bin": "1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c",
    "decay_l3_style.bin": "4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de",
}


def complete_spans(data, marker):
    """Yield inclusive token bounds and payload between successive aligned BOS markers."""
    if len(data) % 2 or data[:2] != marker:
        raise ValueError("Unexpected uint16 packed file layout")
    previous = 0
    position = data.find(marker, len(marker))
    while position != -1:
        if position % 2 == 0:
            yield previous // 2 + 1, position // 2 - 1, data[previous + len(marker):position]
            previous = position
            position = data.find(marker, position + len(marker))
        else:
            position = data.find(marker, position + 1)


@app.function(
    image=modal.Image.debian_slim().add_local_file(__file__, "/root/audit_live_corpus.py"),
    volumes={"/vol": volume.with_mount_options(read_only=True)},
    cpu=1.0,
    memory=1024,
    timeout=450,
    retries=0,
    include_source=False,
)
def audit():
    start = perf_counter()
    corpus = Path("/vol/data/ultrafineweb_3b")
    files = {}
    for name in FILES:
        path = corpus / name
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        files[name] = {
            "sha256": observed,
            "size_bytes": path.stat().st_size,
            "expected_sha256": EXPECTED[name],
            "matches": observed == EXPECTED[name],
        }
    metadata = json.loads((corpus / "metadata.json").read_bytes())
    fingerprint = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    result = {
        "function_call_id": modal.current_function_call_id(),
        "remote_corpus": str(corpus),
        "metadata_fingerprint": fingerprint,
        "files": files,
    }
    if not all(row["matches"] for row in files.values()):
        result["status"] = "At least one corpus file differs from the earlier recorded SHA256"
        result["seconds"] = perf_counter() - start
        return result

    # Whole validation stream. The final span of each file is dropped because the
    # preparer can truncate the last document at the target-file boundary.
    marker = struct.pack("<H", metadata["bos_token_id"])
    validation = [(left, right, span) for left, right, span in
                  complete_spans((corpus / "val_l2.bin").read_bytes(), marker) if span]
    val_spans = Counter(span for _, _, span in validation)
    want_lengths = {len(span) for span in val_spans}
    matching_bytes = set()
    matching_consumed_bytes = set()
    shard_counts = {}
    for name in SHARDS:
        matches = Counter()
        consumed_matches = Counter()
        train_documents = 0
        with (corpus / name).open("rb") as stream:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                for _, right, span in complete_spans(data, marker):
                    if not span:
                        continue
                    train_documents += 1
                    if len(span) in want_lengths and span in val_spans:
                        matches[span] += 1
                        if right <= TRAIN_TARGETS[name]:
                            consumed_matches[span] += 1
        matching_bytes.update(matches)
        matching_consumed_bytes.update(consumed_matches)
        shard_counts[name] = {
            "bounded_nonempty_train_spans": train_documents,
            "train_span_occurrences_matching_validation": sum(matches.values()),
            "unique_matching_validation_spans": len(matches),
            "longest_matching_span_tokens": max((len(span) // 2 for span in matches), default=None),
            "train_span_occurrences_matching_validation_at_least_64_tokens": sum(
                count for span, count in matches.items() if len(span) >= 128
            ),
            "consumed_train_targets": TRAIN_TARGETS[name],
            "consumed_train_span_occurrences_matching_validation": sum(consumed_matches.values()),
            "unique_matching_validation_spans_found_in_consumed_training": len(consumed_matches),
        }
    scored_matches = [
        {"content_start_token_index": left, "content_end_token_index": right,
         "scored_targets_in_payload": min(right, VALIDATION_TARGETS) - left + 1,
         "payload_sha256": hashlib.sha256(span).hexdigest()}
        for left, right, span in validation
        if left <= VALIDATION_TARGETS and span in matching_consumed_bytes
    ]
    result.update({
        "status": "all seven artifact checksums match",
        "scope": "Exact equality of nonempty payload bytes between aligned BOS markers, excluding each file's final span",
        "validation_scope": "Entire frozen val_l2.bin, including all 262144 scored targets",
        "bounded_nonempty_validation_spans": sum(val_spans.values()),
        "unique_validation_spans": len(val_spans),
        "unique_validation_spans_found_in_training": len(matching_bytes),
        "validation_span_occurrences_found_in_training": sum(val_spans[span] for span in matching_bytes),
        "sha256_of_matching_payloads": sorted(hashlib.sha256(span).hexdigest() for span in matching_bytes),
        "unique_validation_spans_found_in_consumed_training": len(matching_consumed_bytes),
        "scored_validation_overlap": {
            "total_scored_targets": VALIDATION_TARGETS,
            "matching_validation_span_occurrences": len(scored_matches),
            "scored_targets_in_exact_matching_payloads": sum(
                row["scored_targets_in_payload"] for row in scored_matches
            ),
            "locations": scored_matches,
        },
        "per_shard": shard_counts,
        "limitations": [
            "The check does not cover truncated file-ending spans, partial matches, near duplicates, or benchmarks.",
            "Packed token span equality is an exact token check and does not establish source document ID overlap.",
            "The current volume is verified against the earlier recorded digests.",
        ],
        "seconds": perf_counter() - start,
    })
    return result


@app.local_entrypoint()
def main():
    report = audit.remote()
    with OUTPUT.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"files", "sha256_of_matching_payloads"}}, indent=2))
