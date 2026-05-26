from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import httpx


COHERE_URL = "https://api.cohere.com/v2/audio/transcriptions"
DEFAULT_MODEL = "cohere-transcribe-03-2026"
DEFAULT_LANGUAGE = "vi"
SUPPORTED_EXTENSIONS = {".flac", ".mp3", ".mpeg", ".mpga", ".ogg", ".wav"}


@dataclass
class SampleResult:
    path: str
    reference: str
    hypothesis: str
    wer: float
    cer: float
    status: str
    error: str | None = None


@dataclass
class RunResult:
    run_index: int
    started_at: float
    elapsed_seconds: float
    rows: list[SampleResult]
    summary: dict[str, object]


CSV_SUMMARY_COLUMNS = [
    "timestamp",
    "run_index",
    "tsv",
    "audio_dir",
    "model",
    "language",
    "seed",
    "limit",
    "samples_total",
    "samples_ok",
    "samples_failed",
    "wer_mean",
    "cer_mean",
    "wer_median",
    "cer_median",
    "elapsed_seconds",
]


def tokenize_words(text: str) -> list[str]:
    return [token for token in text.strip().split() if token]


def levenshtein_distance(source: list[str], target: list[str]) -> int:
    if not source:
        return len(target)
    if not target:
        return len(source)

    previous_row = list(range(len(target) + 1))
    for i, source_token in enumerate(source, start=1):
        current_row = [i]
        for j, target_token in enumerate(target, start=1):
            insertion_cost = current_row[j - 1] + 1
            deletion_cost = previous_row[j] + 1
            substitution_cost = previous_row[j - 1] + (source_token != target_token)
            current_row.append(min(insertion_cost, deletion_cost, substitution_cost))
        previous_row = current_row
    return previous_row[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_tokens = tokenize_words(reference)
    if not reference_tokens:
        return 0.0
    return levenshtein_distance(reference_tokens, tokenize_words(hypothesis)) / len(reference_tokens)


def character_error_rate(reference: str, hypothesis: str) -> float:
    reference_chars = list(reference.strip())
    if not reference_chars:
        return 0.0
    return levenshtein_distance(reference_chars, list(hypothesis.strip())) / len(reference_chars)


def require_api_key() -> str:
    api_key = os.getenv("COHERE_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("COHERE_API_KEY is missing. Set it before running the benchmark.")
    return api_key


def read_tsv_rows(tsv_path: Path) -> list[dict[str, str]]:
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        return [dict(row) for row in reader]


def pick_reference(row: dict[str, str]) -> str:
    reference = row.get("sentence") or row.get("text") or ""
    return reference.strip()


def pick_audio_path(row: dict[str, str], audio_dir: Path) -> Path:
    relative_path = row.get("path", "").strip()
    if not relative_path:
        raise FileNotFoundError("Row is missing the 'path' column.")
    return audio_dir / relative_path


def validate_audio_file(audio_path: Path) -> None:
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {audio_path.suffix}")
    if audio_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")


def transcribe_file(audio_path: Path, *, api_key: str, model: str, language: str, timeout_seconds: float) -> str:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = {"model": model, "language": language}

    with audio_path.open("rb") as handle:
        files = {"file": (audio_path.name, handle, "application/octet-stream")}
        with httpx.Client(timeout=timeout_seconds) as client:
            response = client.post(COHERE_URL, headers=headers, data=data, files=files)

    if response.status_code != 200:
        try:
            payload = response.json()
            message = payload.get("message") or payload.get("detail") or response.text
        except json.JSONDecodeError:
            message = response.text
        raise RuntimeError(f"Cohere returned {response.status_code}: {message}")

    payload = response.json()
    return str(payload.get("text", "")).strip()


def select_rows(rows: list[dict[str, str]], limit: int, seed: int | None = None) -> list[dict[str, str]]:
    if limit <= 0:
        raise ValueError("limit must be greater than zero")
    if len(rows) <= limit:
        return list(rows)
    # Use system PRNG for true randomness (ignore provided seed)
    return random.sample(list(rows), k=limit)


def run_benchmark(rows: Iterable[dict[str, str]], audio_dir: Path, api_key: str, model: str, language: str, timeout_seconds: float) -> list[SampleResult]:
    results: list[SampleResult] = []

    for index, row in enumerate(rows, start=1):
        reference = pick_reference(row)
        audio_path = pick_audio_path(row, audio_dir)
        print(f"[{index}] {audio_path.name}")
        try:
            validate_audio_file(audio_path)
            hypothesis = transcribe_file(
                audio_path,
                api_key=api_key,
                model=model,
                language=language,
                timeout_seconds=timeout_seconds,
            )
            wer = word_error_rate(reference, hypothesis)
            cer = character_error_rate(reference, hypothesis)
            results.append(
                SampleResult(
                    path=str(audio_path),
                    reference=reference,
                    hypothesis=hypothesis,
                    wer=wer,
                    cer=cer,
                    status="ok",
                )
            )
            print(f"    ref: {reference}")
            print(f"    hyp: {hypothesis}")
            print(f"    wer={wer:.4f} cer={cer:.4f}")
        except Exception as exc:  # pragma: no cover - useful for CLI diagnostics
            results.append(
                SampleResult(
                    path=str(audio_path),
                    reference=reference,
                    hypothesis="",
                    wer=0.0,
                    cer=0.0,
                    status="error",
                    error=str(exc),
                )
            )
            print(f"    error: {exc}")

    return results


def summarize(results: list[SampleResult]) -> dict[str, object]:
    successful = [result for result in results if result.status == "ok"]
    failed = [result for result in results if result.status != "ok"]

    summary = {
        "samples_total": len(results),
        "samples_ok": len(successful),
        "samples_failed": len(failed),
        "wer_mean": statistics.mean(result.wer for result in successful) if successful else None,
        "cer_mean": statistics.mean(result.cer for result in successful) if successful else None,
        "wer_median": statistics.median(result.wer for result in successful) if successful else None,
        "cer_median": statistics.median(result.cer for result in successful) if successful else None,
    }
    return summary


def run_once(
    *,
    run_index: int,
    rows: list[dict[str, str]],
    audio_dir: Path,
    api_key: str,
    model: str,
    language: str,
    timeout_seconds: float,
    seed: int,
) -> RunResult:
    selected_rows = select_rows(rows, limit=5, seed=seed + run_index)
    started_at = time.time()
    results = run_benchmark(
        selected_rows,
        audio_dir=audio_dir,
        api_key=api_key,
        model=model,
        language=language,
        timeout_seconds=timeout_seconds,
    )
    elapsed_seconds = time.time() - started_at
    summary = summarize(results)
    return RunResult(
        run_index=run_index,
        started_at=started_at,
        elapsed_seconds=round(elapsed_seconds, 2),
        rows=results,
        summary=summary,
    )


def save_run_report(
    *,
    output_dir: Path,
    tsv_path: Path,
    audio_dir: Path,
    model: str,
    language: str,
    seed: int,
    limit: int,
    run_result: RunResult,
) -> Path:
    report = {
        "tsv": str(tsv_path),
        "audio_dir": str(audio_dir),
        "model": model,
        "language": language,
        "seed": seed,
        "limit": limit,
        "run_index": run_result.run_index,
        "started_at": run_result.started_at,
        "elapsed_seconds": run_result.elapsed_seconds,
        "summary": run_result.summary,
        "samples": [asdict(result) for result in run_result.rows],
    }

    timestamp = int(time.time())
    report_path = output_dir / f"cohere_vi_benchmark_run{run_result.run_index}_{timestamp}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report_path


def append_csv_summary(
    *,
    csv_path: Path,
    timestamp: float,
    tsv_path: Path,
    audio_dir: Path,
    model: str,
    language: str,
    seed: int,
    limit: int,
    run_index: int,
    run_result: RunResult,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()

    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_SUMMARY_COLUMNS)
        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp)),
                "run_index": run_index,
                "tsv": str(tsv_path),
                "audio_dir": str(audio_dir),
                "model": model,
                "language": language,
                "seed": seed,
                "limit": limit,
                **run_result.summary,
                "elapsed_seconds": run_result.elapsed_seconds,
            }
        )


def write_csv_final_summary(
    *,
    csv_path: Path,
    timestamp: float,
    tsv_path: Path,
    audio_dir: Path,
    model: str,
    language: str,
    seed: int,
    runs: int,
    limit: int,
    final_summary: dict[str, object],
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp)),
                "run_index": f"final_{runs}",
                "tsv": str(tsv_path),
                "audio_dir": str(audio_dir),
                "model": model,
                "language": language,
                "seed": seed,
                "limit": limit,
                **final_summary,
                "elapsed_seconds": "",
            }
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a small Cohere STT benchmark over Common Voice Vietnamese data.")
    parser.add_argument("--tsv", default="dataset/train.tsv", help="Path to the Common Voice TSV file.")
    parser.add_argument("--audio-dir", default="dataset/clips", help="Directory containing the audio clips.")
    parser.add_argument("--limit", type=int, default=5, help="How many clips to benchmark.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when sampling rows.")
    parser.add_argument("--runs", type=int, default=1, help="How many rounds to run. Use 0 for infinite loop.")
    parser.add_argument("--interval-seconds", type=int, default=60, help="Seconds to wait between rounds.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Cohere transcription model name.")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Language code passed to Cohere.")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds.")
    parser.add_argument("--output-dir", default="results", help="Directory for benchmark reports.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    tsv_path = Path(args.tsv)
    audio_dir = Path(args.audio_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_summary_path = output_dir / "cohere_vi_benchmark_summary.csv"

    rows = read_tsv_rows(tsv_path)
    api_key = require_api_key()
    round_count = 0
    aggregate_results: list[SampleResult] = []

    try:
        while True:
            round_count += 1
            print(f"\n=== Round {round_count} ===")
            run_result = run_once(
                run_index=round_count,
                rows=rows,
                audio_dir=audio_dir,
                api_key=api_key,
                model=args.model,
                language=args.language,
                timeout_seconds=args.timeout,
                seed=args.seed,
            )
            aggregate_results.extend(run_result.rows)
            report_path = save_run_report(
                output_dir=output_dir,
                tsv_path=tsv_path,
                audio_dir=audio_dir,
                model=args.model,
                language=args.language,
                seed=args.seed,
                limit=5,
                run_result=run_result,
            )
            append_csv_summary(
                csv_path=csv_summary_path,
                timestamp=run_result.started_at,
                tsv_path=tsv_path,
                audio_dir=audio_dir,
                model=args.model,
                language=args.language,
                seed=args.seed,
                limit=5,
                run_index=run_result.run_index,
                run_result=run_result,
            )
            print("Summary")
            print(json.dumps(run_result.summary, ensure_ascii=False, indent=2))
            print(f"Report saved to: {report_path}")
            print(f"CSV summary updated: {csv_summary_path}")

            if args.runs > 0 and round_count >= args.runs:
                break

            print(f"Waiting {args.interval_seconds} seconds before next round...")
            time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        print("\nStopped by user.")

    final_summary = summarize(aggregate_results)
    final_report = {
        "tsv": str(tsv_path),
        "audio_dir": str(audio_dir),
        "model": args.model,
        "language": args.language,
        "seed": args.seed,
        "runs": round_count,
        "limit": 5,
        "interval_seconds": args.interval_seconds,
        "summary": final_summary,
        "samples": [asdict(result) for result in aggregate_results],
    }
    final_report_path = output_dir / f"cohere_vi_benchmark_final_{int(time.time())}.json"
    final_report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    final_csv_path = output_dir / "cohere_vi_benchmark_summary_final.csv"
    write_csv_final_summary(
        csv_path=final_csv_path,
        timestamp=time.time(),
        tsv_path=tsv_path,
        audio_dir=audio_dir,
        model=args.model,
        language=args.language,
        seed=args.seed,
        runs=round_count,
        limit=5,
        final_summary=final_summary,
    )

    print("\nFinal summary")
    print(json.dumps(final_summary, ensure_ascii=False, indent=2))
    print(f"Final report saved to: {final_report_path}")
    print(f"Final CSV saved to: {final_csv_path}")

    return 0 if final_summary["samples_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())