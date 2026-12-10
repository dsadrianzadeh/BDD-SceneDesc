"""Stage 3 of the Caption Augmentation Pipeline: Caption Ranking.

This module selects the three best paraphrases of every caption by mean
similarity score. Eight paraphrase-generation runs each produce one
caption CSV and one matching similarity CSV (the `mean` column written
by Stage 2b). The two files of a run are aligned by row position, and
the runs are aligned with one another by row position as well; image
names are not compared across runs. For every row position, the module
gathers the eight candidate captions with their mean similarity scores,
ranks them in descending order of score, and keeps the three best. The
kept captions are written to three CSV files (rank 1, rank 2, and rank
3) in `WORK_DIR`. A plain-text similarity report (mean, minimum, 5th
percentile, median, 95th percentile, and maximum of the selected
scores) is written next to each CSV.
"""

from __future__ import annotations

import csv
import os
import time

from pathlib import Path
from typing import List, Tuple

# ----------------------------------------------------------------------
# Path Configuration
# ----------------------------------------------------------------------

SCRIPT_DIR: Path = Path(__file__).resolve().parent

# Directory that holds the input CSVs and receives the outputs; it
# defaults to the directory of this script.
WORK_DIR: Path = Path(
    os.getenv(
        key="WORK_DIR",
        default=str(SCRIPT_DIR),
    )
).expanduser()

# Eight `(caption_csv, similarity_csv)` pairs, one per run. The order
# affects only tie-breaking, because the sort in `main` is stable.
_PAIRS: List[Tuple[str, str]] = [
    (
        "caption_generated_exp12L_v1_s2.csv",
        "caption_generated_exp12L_v1_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12L_v2_s2.csv",
        "caption_generated_exp12L_v2_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12M_v1_s2.csv",
        "caption_generated_exp12M_v1_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12M_v2_s2.csv",
        "caption_generated_exp12M_v2_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12MoE_v1_s2.csv",
        "caption_generated_exp12MoE_v1_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12MoE_v2_s2.csv",
        "caption_generated_exp12MoE_v2_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12Q_v1_s2.csv",
        "caption_generated_exp12Q_v1_s2_similarities.csv",
    ),
    (
        "caption_generated_exp12Q_v2_s2.csv",
        "caption_generated_exp12Q_v2_s2_similarities.csv",
    ),
]

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# CSV Readers
# ----------------------------------------------------------------------

def _read_caption_csv(path: Path) -> List[Tuple[str, str]]:
    """Read a caption CSV into `(image, caption)` tuples.

    Leading and trailing whitespace is removed from both fields, and
    rows whose image name is empty are skipped. The order of the file is
    preserved.

    Parameters
    ----------
    path : Path
        Location of a CSV file with `image` and `caption` columns.

    Returns
    -------
    list of tuple of (str, str)
        One `(image, caption)` tuple per row with a nonempty image name,
        in file order.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If the file lacks the `image` or `caption` column.
    """
    rows: List[Tuple[str, str]] = []
    with open(
        path,
        mode="r",
        newline="",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)
        for row in reader:
            img: str = row["image"].strip()
            cap: str = row["caption"].strip()
            if img:
                rows.append((img, cap))
    return rows


def _read_similarity_csv(path: Path) -> List[float]:
    """Read the `mean` column of a similarity CSV.

    Rows whose image name is empty after whitespace is stripped are
    skipped, which applies the same rule as `_read_caption_csv` and
    keeps the two files of a run aligned. The order of the file is
    preserved.

    Parameters
    ----------
    path : Path
        Location of a CSV file with `image` and `mean` columns.

    Returns
    -------
    list of float
        One mean similarity score per row with a nonempty image name, in
        file order.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If the file lacks the `image` or `mean` column.
    ValueError
        If a `mean` value cannot be converted to `float`.
    """
    means: List[float] = []
    with open(
        path,
        mode="r",
        newline="",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)
        for row in reader:
            img: str = row["image"].strip()
            if img:
                means.append(float(row["mean"]))
    return means

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Quantile Helper
# ----------------------------------------------------------------------

def _p(
    sorted_vals: List[float],
    q: float,
) -> float:
    """Return the value at a given percentile of a sorted list.

    The position is `int(q * len(sorted_vals))`, that is, the fraction
    `q` of the list length rounded down, clamped to valid positions. No
    interpolation is performed, so `q=0.0` returns the minimum and
    `q=1.0` returns the maximum.

    Parameters
    ----------
    sorted_vals : list of float
        Values sorted from smallest to largest.
    q : float
        Fraction between 0 and 1 (e.g., 0.05 for the 5th percentile and
        0.50 for the median).

    Returns
    -------
    float
        Value at the requested position.

    Raises
    ------
    IndexError
        If `sorted_vals` is empty.
    """
    return sorted_vals[
        max(0, min(len(sorted_vals) - 1, int(q * len(sorted_vals))))
    ]

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------

def _write_caption_csv(
    path: Path,
    rows: List[Tuple[str, str]],
) -> None:
    """Write `(image, caption)` tuples to a CSV file.

    The output uses a fixed quoting convention: the header and image
    names are unquoted, and captions are always enclosed in double
    quotes. Double quotes inside a caption are not escaped, so such a
    caption would break the CSV structure. Every row ends with a single
    line feed.

    Parameters
    ----------
    path : Path
        Destination of the output CSV file.
    rows : list of tuple of (str, str)
        `(image, caption)` tuples in output order.

    Returns
    -------
    None
    """
    with open(
        file=path,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        # Write the header and rows manually to apply the quoting
        # convention exactly: image unquoted, caption double-quoted.
        f.write("image,caption\n")

        # `writer` is created but not used; every row is written
        # directly with `f.write` below.
        writer = csv.writer(
            f,
            quoting=csv.QUOTE_NONE,
            escapechar="\\",
        )
        for img, cap in rows:
            f.write(f"{img},\"{cap}\"\n")


def _write_similarity_report(
    path: Path,
    label: str,
    mean_scores: List[float],
) -> None:
    """Print and save summary statistics for one ranked output file.

    The report lists the row count and the mean, minimum, 5th
    percentile, median, 95th percentile, and maximum of the selected
    mean scores. The same text is printed to standard output and written
    to `path`.

    Parameters
    ----------
    path : Path
        Destination of the TXT report.
    label : str
        Short label shown in the report header.
    mean_scores : list of float
        Selected mean score of each row for this rank.

    Returns
    -------
    None

    Raises
    ------
    IndexError
        If `mean_scores` is empty. The mean, minimum, and maximum lines
        fall back to "N/A", but the percentile lines do not.
    """
    _n: int = len(mean_scores)
    sorted_scores: List[float] = sorted(mean_scores)

    _sep: str = "-" * 60
    _lines: List[str] = [
        "",
        _sep,
        f"SIMILARITY REPORT  -  {label}",
        _sep,
        f"  Rows           : {_n}",
        _sep,
        "  Selected Mean Score (Metric-1 + Metric-2) / 2",
        _sep,
        f"  Mean   : {sum(sorted_scores) / _n:.4f}" if _n else "  Mean   : N/A",
        f"  Min    : {sorted_scores[0]:.4f}"         if _n else "  Min    : N/A",
        f"  P05    : {_p(sorted_scores, 0.05):.4f}",
        f"  Median : {_p(sorted_scores, 0.50):.4f}",
        f"  P95    : {_p(sorted_scores, 0.95):.4f}",
        f"  Max    : {sorted_scores[-1]:.4f}"        if _n else "  Max    : N/A",
        f"{_sep}\n",
    ]

    report_str: str = "\n".join(_lines)
    print(report_str)

    with open(
        file=path,
        mode="w",
        encoding="utf-8",
    ) as f:
        f.write(report_str)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Main Workflow
# ----------------------------------------------------------------------

def main() -> None:
    """Run Stage 3 end to end.

    This function reads the caption and similarity files of all eight
    runs and checks that every pair, and every run, has the same number
    of rows. For each row position, it ranks the eight candidates by
    mean similarity score (ties keep the order of `_PAIRS`) and keeps
    the three best. Finally, it writes one caption CSV and one
    similarity report per rank to `WORK_DIR`.

    Raises
    ------
    ValueError
        If a caption file and its similarity file differ in row count,
        or if the eight runs differ in row count from one another.
    """

    # ------------------------------------------------------------------
    # 1. File Reading and Row Count Verification
    # ------------------------------------------------------------------
    
    # all_captions[file_idx][row_idx] -> (image, caption)
    # all_means[file_idx][row_idx] -> mean similarity score
    all_captions: List[List[Tuple[str, str]]] = []
    all_means: List[List[float]] = []

    for cap_name, sim_name in _PAIRS:
        cap_path: Path = WORK_DIR / cap_name
        sim_path: Path = WORK_DIR / sim_name

        print(f"[INFO] Reading captions: {cap_path}\n")
        cap_rows = _read_caption_csv(path=cap_path)

        print(f"[INFO] Reading similarities: {sim_path}\n")
        sim_means = _read_similarity_csv(path=sim_path)

        # Captions and scores are aligned by position, so counts must
        # match.
        if len(cap_rows) != len(sim_means):
            raise ValueError(
                f"[ValueError] Row count mismatch between\n"
                f"    - {cap_path} ({len(cap_rows)} rows)\n"
                f"    - {sim_path} ({len(sim_means)} rows)\n"
            )
        all_captions.append(cap_rows)
        all_means.append(sim_means)

    # Verify that all runs have the same number of rows.
    n_rows: int = len(all_captions[0])
    for idx, cap_rows in enumerate(all_captions):
        if len(cap_rows) != n_rows:
            raise ValueError(
                f"[ValueError] File {_PAIRS[idx][0]} has "
                f"{len(cap_rows)} rows but expected {n_rows}.\n"
            )
    print(f"[INFO] Total rows per file: {n_rows}\n")
    
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 2. Candidate Ranking by Mean Similarity Score
    # ------------------------------------------------------------------
    
    # Index 0 holds rank 1 (best), index 1 rank 2, and index 2 rank 3.
    # ranked_captions[rank][row_idx] -> (image, caption)
    # ranked_means[rank][row_idx] -> selected mean score
    ranked_captions: List[List[Tuple[str, str]]] = [[], [], []]
    ranked_means: List[List[float]] = [[], [], []]

    for row_idx in range(n_rows):
        # Pair each run's score for this row with the run index.
        candidates: List[Tuple[float, int]] = [
            (all_means[file_idx][row_idx], file_idx)
            for file_idx in range(len(_PAIRS))
        ]
        
        # Sort in descending order of score. The sort is stable, so ties
        # are broken by the order of `_PAIRS`.
        candidates.sort(
            key=lambda x: x[0],
            reverse=True,
        )

        for rank in range(3):
            best_mean, best_file = candidates[rank]
            img, cap = all_captions[best_file][row_idx]
            ranked_captions[rank].append((img, cap))
            ranked_means[rank].append(best_mean)
            
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 3. Output CSV and Similarity Report for Each Rank
    # ------------------------------------------------------------------
    
    _rank_labels: List[Tuple[str, str, str]] = [
        (
            "captions_r1.csv",
            "captions_r1_similarity_report.txt",
            "R1 (Rank 1 - Highest Mean)",
        ),
        (
            "captions_r2.csv",
            "captions_r2_similarity_report.txt",
            "R2 (Rank 2 - Second Highest Mean)",
        ),
        (
            "captions_r3.csv",
            "captions_r3_similarity_report.txt",
            "R3 (Rank 3 - Third Highest Mean)",
        ),
    ]

    for rank, (csv_name, txt_name, label) in enumerate(_rank_labels):
        csv_out: Path = WORK_DIR / csv_name
        txt_out: Path = WORK_DIR / txt_name

        print(f"[INFO] Writing {csv_out}\n")
        _write_caption_csv(
            path=csv_out,
            rows=ranked_captions[rank],
        )

        print(f"[INFO] Writing {txt_out}\n")
        _write_similarity_report(
            path=txt_out,
            label=label,
            mean_scores=ranked_means[rank],
        )
        
    # ------------------------------------------------------------------


# ----------------------------------------------------------------------

if __name__ == "__main__":

    # Report total wall-clock time as hours, minutes, and seconds.
    _t0: float = time.perf_counter()
    main()
    _elapsed: float = time.perf_counter() - _t0
    _h: int = int(_elapsed // 3600)
    _m: int = int((_elapsed % 3600) // 60)
    _s: float = _elapsed % 60
    print(
        f"[INFO] Total elapsed time: {_h:02d}h {_m:02d}m {_s:05.2f}s\n"
    )
