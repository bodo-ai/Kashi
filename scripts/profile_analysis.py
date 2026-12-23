"""
Analyze a vLLM PyTorch profiler trace using Perfetto.

Outputs:
    <profile_name>_summary.csv - Summary of approximate prefill/decode timings and kernel counts.
    <profile_name>_top_kernels.csv - Top kernel calls by total duration.

Example usage:
    python analyze_profile.py profile/rank0.pt.trace.json.gz --output-dir analysis/
"""

import argparse
import csv
from pathlib import Path

from perfetto.trace_processor import TraceProcessor

# Classify GPU execution iterations by inference stage and construct
# contiguous time intervals for attributing GPU kernels to each stage.
# Assumes GPU execution annotations form a single, non-overlapping sequence
# across all tracks. Intervals may include gaps between iterations.
INTERVALS_CTE = """
WITH steps AS (
    SELECT
        id,
        ts,
        dur,
        name,
        CASE
            WHEN name GLOB 'execute_context_0(0)_generation_*'
                THEN 'Decode'
            WHEN name GLOB 'execute_context_*_generation_0(0)'
                THEN 'Prefill'
            ELSE 'Mixed'
        END AS stage
    FROM slice
    WHERE name GLOB 'execute_context_*'
        AND name != 'execute_context_0(0)_generation_0(0)'
        AND dur > 0
        AND category = 'gpu_user_annotation'
),
intervals AS (
    SELECT
        stage,
        ts AS start_ts,
        COALESCE(
            LEAD(ts) OVER (ORDER BY ts, id),
            ts + dur
        ) AS end_ts
    FROM steps
)
"""


# Get the an estimate for the wall-clock time spent in each inference stage.
#
# Example output:
#
# | stage | iterations | total_wall_ms |
# | --- | --- | --- |
# | Decode | 31 | 964.615 |
# | Prefill | 1 | 97.129 |
STAGE_TIMINGS_QUERY = (
    INTERVALS_CTE
    + """
SELECT
    stage,
    COUNT(*) AS iterations,
    ROUND(SUM(end_ts - start_ts) / 1e6, 3) AS total_wall_ms
FROM intervals
GROUP BY stage;
"""
)

# Get the an estimate for the time spent in each inference stage on the GPU
# and approximate compute kernel counts (excluding copies).
#
# Example output:
#
# | stage | kernel_count | total_kernel_ms | avg_kernel_us |
# | --- | --- | --- | --- |
# | Decode | 40537 | 963.51 | 23.769 |
# | Prefill | 1819 | 49.095 | 26.99 |
STAGE_KERNELS_QUERY = (
    INTERVALS_CTE
    + """
SELECT
    i.stage,
    COUNT(k.id) AS kernel_count,
    ROUND(SUM(k.dur) / 1e6, 3) AS total_kernel_ms,
    ROUND(AVG(k.dur) / 1e3, 3) AS avg_kernel_us
FROM intervals i
JOIN slice k
    ON k.ts >= i.start_ts
    AND k.ts < i.end_ts
WHERE k.category = 'kernel'
    AND k.dur > 0
GROUP BY i.stage;
"""
)


# Get the top kernel calls by total duration.
TOP_KERNELS_QUERY = """
SELECT
    name,
    COUNT(*) AS calls,
    ROUND(SUM(dur) / 1e6, 3) AS total_ms,
    ROUND(AVG(dur) / 1e3, 3) AS avg_us
FROM slice
WHERE category = 'kernel'
    AND dur > 0
GROUP BY name
ORDER BY SUM(dur) DESC, name
LIMIT 30;
"""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "profile",
        type=Path,
        help="Path to a PyTorch profiler .json or .json.gz trace.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to the profile's parent directory.",
    )

    return parser.parse_args()


def analyze_stages(tp):
    """Calculate wall time and kernel counts for each execution stage."""
    timings = {row.stage: row for row in tp.query(STAGE_TIMINGS_QUERY)}

    kernels = {row.stage: row for row in tp.query(STAGE_KERNELS_QUERY)}

    print("\nStage breakdown:")

    for stage, timing in timings.items():
        kernel = kernels.get(stage)

        print(
            f"  {stage}: "
            f"iterations={timing.iterations}, "
            f"wall_ms={timing.total_wall_ms}, "
            f"kernels={kernel.kernel_count if kernel else 0}"
        )

    if "Mixed" in timings:
        print(
            "WARNING: Mixed prefill/decode iterations detected. "
            "These are excluded from the summary CSV."
        )

    if "Prefill" not in timings:
        print("WARNING: No pure prefill iterations on selected track.")

    if "Decode" not in timings:
        print("WARNING: No pure decode iterations on selected track.")

    return {
        "prefill_time_ms": (
            timings["Prefill"].total_wall_ms if "Prefill" in timings else 0.0
        ),
        "decode_time_ms": (
            timings["Decode"].total_wall_ms if "Decode" in timings else 0.0
        ),
        "prefill_kernel_count": (
            kernels["Prefill"].kernel_count if "Prefill" in kernels else 0
        ),
        "decode_kernel_count": (
            kernels["Decode"].kernel_count if "Decode" in kernels else 0
        ),
    }


def analyze_top_kernels(tp):
    """Return the top 30 kernels by cumulative GPU execution time."""
    return [
        {
            "name": row.name,
            "calls": row.calls,
            "total_ms": row.total_ms,
            "avg_us": row.avg_us,
        }
        for row in tp.query(TOP_KERNELS_QUERY)
    ]


def write_tsv(path, rows, fieldnames):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    profile = args.profile.resolve()

    if not profile.is_file():
        raise FileNotFoundError(profile)

    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else profile.parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    profile_name = profile.name.removesuffix(".gz").removesuffix(".json")

    summary_path = output_dir / f"{profile_name}_summary.tsv"
    kernels_path = output_dir / f"{profile_name}_top_kernels.tsv"

    print(f"Loading profile: {profile}")

    with TraceProcessor(trace=str(profile)) as tp:
        summary = analyze_stages(tp)
        top_kernels = analyze_top_kernels(tp)

    write_tsv(
        summary_path,
        [summary],
        fieldnames=[
            "prefill_time_ms",
            "decode_time_ms",
            "prefill_kernel_count",
            "decode_kernel_count",
        ],
    )

    write_tsv(
        kernels_path,
        top_kernels,
        fieldnames=[
            "name",
            "calls",
            "total_ms",
            "avg_us",
        ],
    )

    print("\nAnalysis complete:")
    print(f"  Summary:     {summary_path}")
    print(f"  Top kernels: {kernels_path}")


if __name__ == "__main__":
    main()
