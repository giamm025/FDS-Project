"""Screen consumed training for validation near-overlap and benchmark passages.

Uses the original tokenizer and a verifying 16-token rolling scan.
Reads the training volume only, with one CPU allocation and no GPU.
"""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

import modal


APP = modal.App("miniple-track-a-passage-audit")
VOLUME = modal.Volume.from_name("miniple-storage", create_if_missing=False)
CORPUS = Path("/vol/data/ultrafineweb_3b")
WIDTH = 16
TARGETS = {
    "stage1_l2.bin": 1_499_955_200,
    "decay_l2.bin": 899_973_120,
    "decay_l3_qa.bin": 299_991_040,
    "decay_l3_style.bin": 299_991_040,
}
TASKS = (
    ("hellaswag", "Rowan/hellaswag", None, "validation", "218ec52e09a7e7462a5400043bb9a69a41d06b76", 10042),
    ("piqa", "baber/piqa", None, "validation", "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1", 1838),
    ("arc_easy", "allenai/ai2_arc", "ARC-Easy", "test", "210d026faf9955653af8916fad021475a3f00453", 2376),
    ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge", "test", "210d026faf9955653af8916fad021475a3f00453", 1172),
)
image = (
    modal.Image.from_id("im-rYeD0OcxUPNwZYgQfv3z2S")
    .add_local_file(__file__, "/root/modal_passage_audit.py")
)
if modal.is_local():
    source = Path(__file__).with_name("scan_passages.cpp")
    image = image.add_local_file(source, "/root/scan_passages.cpp")


def passages(tokens):
    return {tuple(tokens[i:i + WIDTH]) for i in range(0, len(tokens) - WIDTH + 1, WIDTH)}


def validation_patterns(data):
    markers = [offset for offset in range(0, len(data) - 1, 2)
               if data[offset:offset + 2] == b"\xf7\x7f"]
    for left, right in zip(markers, markers[1:]):
        if left // 2 >= 262_144:
            break
        tokens = memoryview(data)[left + 2:right].cast("H")
        if tokens:
            yield left // 2 + 1, passages(tokens)


def fields(task, row):
    if task == "hellaswag":
        prompt, choices = row["ctx"], row["endings"]
    elif task == "piqa":
        prompt, choices = row["goal"], (row["sol1"], row["sol2"])
    else:
        prompt, choices = row["question"], row["choices"]["text"]
    return [prompt, *choices, *(prompt + " " + choice for choice in choices)]


def verify_hashes(corpus):
    expected = {
        "stage1_l2.bin": "9f00d14ab300ca87c502f5f7ac5a74b2a17c2acab62f82e9f8513501cbdde454",
        "decay_l2.bin": "138786abc20a07f3e162b815ac71029fe65dbfd07cec06ea013499b0323fe007",
        "decay_l3_qa.bin": "1c50faaeecd7f1b4dfbe3633c2482328336eab3125944c5cfde99382252f5b4c",
        "decay_l3_style.bin": "4781f76e372668310009b5f67578fb6393856212ac2853c3bf6554df4cd510de",
        "val_l2.bin": "cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8",
        "tokenizer.json": "78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272",
    }
    for name, digest in expected.items():
        with (corpus / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected token artifact SHA256: {name}")
    return expected


def check_scanner(binary, directory):
    synthetic = directory / "check.bin"
    synthetic.write_bytes(struct.pack("<35H", 32759, *range(1, 17), 32759, *range(2, 18), 32759))
    patterns = directory / "check.txt"
    patterns.write_text("0 " + " ".join(map(str, range(1, 17))) + "\n"
                        "1 " + " ".join(map(str, range(2, 18))) + "\n"
                        "2 " + " ".join(map(str, (*range(10, 17), 32759, *range(2, 10)))) + "\n")
    output = subprocess.check_output([binary, patterns, synthetic, "34"], text=True)
    if output.splitlines() != ["0\t0", "17\t1"]:
        raise RuntimeError(f"Passage scanner failed its exact and BOS boundary fixture: {output!r}")


@APP.function(image=image, cpu=2, memory=4096, timeout=600, retries=0, include_source=False,
              volumes={"/vol": VOLUME.with_mount_options(read_only=True)})
def audit():
    start = perf_counter()
    if sys.byteorder != "little":
        raise RuntimeError("The audit expects little-endian uint16 tokens")
    hashes = verify_hashes(CORPUS)
    os.environ["HF_HOME"] = "/tmp/miniple-audit-hf"
    from datasets import load_dataset
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(CORPUS / "tokenizer.json"))
    pattern_ids = {}
    references = defaultdict(list)

    def index(pattern_set, source, example):
        for pattern in sorted(pattern_set):
            key = pattern_ids.setdefault(pattern, len(pattern_ids))
            references[key].append((source, example))

    validation = {}
    for offset, anchors in validation_patterns((CORPUS / "val_l2.bin").read_bytes()):
        if len(anchors) >= 4:
            validation[offset] = len(anchors)
            index(anchors, "validation", offset)

    task_stats = {}
    for task, repository, config, split, revision, expected_count in TASKS:
        info = {"repository": repository, "revision": revision, "split": split,
                "expected_examples": expected_count}
        try:
            rows = load_dataset(repository, config, split=split, revision=revision)
            if len(rows) != expected_count:
                raise ValueError(f"Expected {expected_count} rows, observed {len(rows)}")
            eligible = 0
            for number, row in enumerate(rows):
                unique = set()
                for text in fields(task, row):
                    unique.update(passages(tokenizer.encode(text, add_special_tokens=False).ids))
                if unique:
                    eligible += 1
                    index(unique, task, number)
            info.update(status="complete", examples_with_passages=eligible)
        except Exception as error:
            info.update(status="incomplete", error_type=type(error).__name__, error=str(error)[:350])
        task_stats[task] = info

    benchmark_hits = defaultdict(set)
    validation_hits = {}
    counts = {}
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        binary = directory / "scan_passages"
        subprocess.run(["g++", "-O3", "-std=c++17", "/root/scan_passages.cpp", "-o", binary], check=True)
        check_scanner(binary, directory)
        patterns = directory / "patterns.txt"
        with patterns.open("w") as stream:
            for tokens, pattern in pattern_ids.items():
                print(pattern, *tokens, file=stream)

        def finish_document(hits, shard, document):
            for example, count in hits.items():
                if count * 5 >= validation[example] * 4 and example not in validation_hits:
                    validation_hits[example] = {
                        "validation_payload_start": example, "matched_passages": count,
                        "validation_passages": validation[example],
                        "training_shard": shard, "training_document_bos_index": document,
                    }

        for shard, targets in TARGETS.items():
            previous = None
            hits = Counter()
            emitted = 0
            with subprocess.Popen([binary, patterns, CORPUS / shard, str(targets)],
                                  stdout=subprocess.PIPE, text=True) as process:
                for line in process.stdout:
                    doc, pattern = map(int, line.split())
                    if previous != doc:
                        finish_document(hits, shard, previous)
                        hits.clear()
                        previous = doc
                    for source, example in references[pattern]:
                        if source == "validation":
                            hits[example] += 1
                        else:
                            benchmark_hits[source].add(example)
                    emitted += 1
                if process.wait():
                    raise RuntimeError(f"Passage scan failed for {shard}")
            finish_document(hits, shard, previous)
            counts[shard] = {"training_targets": targets, "anchor_document_matches": emitted}

    for name, info in task_stats.items():
        if info["status"] == "complete":
            info["examples_with_training_passage"] = len(benchmark_hits[name])
            info["first_matched_row_indices"] = sorted(benchmark_hits[name])[:20]

    return {
        "modal_call_id": modal.current_function_call_id(), "worker_seconds": perf_counter() - start,
        "corpus_sha256": hashes, "scanner_fixture": "exact matches and BOS boundary passed",
        "passage_tokens": WIDTH, "distinct_passages": len(pattern_ids),
        "validation": {
            "scored_prefix_targets": 262144, "complete_spans_with_four_distinct_passages": len(validation),
            "candidate_rule": "At least 80% of distinct non-overlapping passages match the same training span",
            "matched_spans": sorted(validation_hits.values(), key=lambda row: row["validation_payload_start"]),
        },
        "benchmarks": task_stats, "scanned_training": counts,
        "limitations": [
            "The screen checks selected token passages. Matches can be boilerplate or duplicated source text.",
            "Extra edits, tokenization context, transpositions and shorter text can evade this screen.",
            "Benchmark passage hits do not establish full item or answer leakage.",
            "The fixed validation scoring and benchmark runs are unchanged.",
        ],
    }


@APP.local_entrypoint()
def main():
    report = audit.remote()
    output = Path(os.environ.get("MINIPLE_AUDIT_OUTPUT", "submission/evidence/passage_audit.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Modal call {report['modal_call_id']}; "
          f"{len(report['validation']['matched_spans'])} validation candidates")
    print({name: row.get("examples_with_training_passage", row["status"])
           for name, row in report["benchmarks"].items()})
