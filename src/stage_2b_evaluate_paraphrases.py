"""Stage 2b of the Caption Augmentation Pipeline: Paraphrase Evaluation.

This module compares each main caption with its paraphrase and measures
how closely the two agree in meaning. Two similarity scores are computed
for every pair: Metric-1 is the cosine similarity from a first
sentence-embedding model, and Metric-2 is either the cosine similarity
from a second embedding model (the default) or the ROUGE-L F1 score,
which measures word overlap. The mean of the two scores is also
reported. Captions are paired by row position, not by image name. The
module writes the per-pair scores to a CSV file and a summary of each
score distribution to a text report. It only measures similarity; it
does not filter or change any caption.
"""

from __future__ import annotations

import csv
import os
import torch
import time

from pathlib import Path
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Device Configuration
# ----------------------------------------------------------------------

# `LOCAL_RANK` is exported by `torchrun` and similar launchers; it
# defaults to "0" for single-process runs. SLURM alone exports
# `SLURM_LOCALID`, not `LOCAL_RANK`. The metric models fall back to the
# CPU when no GPU is available.
_local_rank: int = int(
    os.environ.get(
        key="LOCAL_RANK",
        default="0",
    )
)

device: torch.device = torch.device(
    f"cuda:{_local_rank}" if torch.cuda.is_available() else "cpu"
)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Path Configuration
# ----------------------------------------------------------------------

SCRIPT_DIR: Path = Path(__file__).resolve().parent

INPUT_MAIN_CSV: Path = Path(
    os.getenv(
        key="INPUT_MAIN_CSV",
        default=str(SCRIPT_DIR / "captions.csv"),
    )
).expanduser()

INPUT_PARA_CSV: Path = Path(
    os.getenv(
        key="INPUT_PARA_CSV",
        default=str(SCRIPT_DIR / "caption_generated.csv"),
    )
).expanduser()

OUTPUT_SIM_CSV: Path = Path(
    os.getenv(
        key="OUTPUT_SIM_CSV",
        default=str(SCRIPT_DIR / "caption_similarities.csv"),
    )
).expanduser()

OUTPUT_SIM_TXT: Path = Path(
    os.getenv(
        key="OUTPUT_SIM_TXT",
        default=str(SCRIPT_DIR / "similarity_report.txt"),
    )
).expanduser()

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Metric Configuration
# ----------------------------------------------------------------------

METRIC_1_MODEL_NAME: str = os.getenv(
    key="METRIC_1_MODEL_NAME",
    default="sentence-transformers/paraphrase-mpnet-base-v2",
)

METRIC_2_MODEL_NAME: str = os.getenv(
    key="METRIC_2_MODEL_NAME",
    default="BAAI/bge-large-en-v1.5",
)

BATCH_SIZE: int = int(
    os.getenv(
        key="BATCH_SIZE",
        default="64",
    )
)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# CSV Reader
# ----------------------------------------------------------------------

def _read_caption_csv(path: Path) -> Tuple[List[str], List[str]]:
    """Read a CSV of image names and captions into two parallel lists.

    The file must contain the columns `image` and `caption`. Leading and
    trailing whitespace is removed from both fields, and rows whose
    image name is empty are skipped. The order of the file is preserved,
    so the same position in both lists refers to the same row.

    Parameters
    ----------
    path : Path
        Location of the CSV file.

    Returns
    -------
    images : list of str
        Image names, in file order.
    captions : list of str
        Captions, in file order, aligned with `images`.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If the file lacks the `image` or `caption` column.
    """
    images: List[str] = []
    captions: List[str] = []
    with open(
        file=path,
        mode="r",
        newline="",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f=f)
        for row in reader:
            img: str = row["image"].strip()
            cap: str = row["caption"].strip()
            if img:
                images.append(img)
                captions.append(cap)
    return images, captions

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Score Computation
# ----------------------------------------------------------------------

def _compute_scores(
    embed_model: SentenceTransformer,
    scorer_obj: Optional[rouge_scorer.RougeScorer],
    embed_model_2: Optional[SentenceTransformer],
    texts_a: List[str],
    texts_b: List[str],
) -> Tuple[List[float], List[float]]:
    """Score how similar each main caption is to its paraphrase.

    Metric-1 is the cosine similarity between sentence embeddings from
    the first model. Metric-2 is either the cosine similarity from a
    second embedding model (the default) or the ROUGE-L F1 score, which
    measures word overlap through the longest common subsequence. For
    each embedding model, the main captions and the paraphrases are
    encoded together in a single call, in batches of `BATCH_SIZE`, on
    the device that holds the model. The embeddings are normalized to
    unit length, so a dot product equals the cosine similarity. Every
    score is clamped to `[0, 1]`.

    Parameters
    ----------
    embed_model : SentenceTransformer
        Embedding model used for Metric-1.
    scorer_obj : rouge_scorer.RougeScorer or None
        ROUGE-L scorer, used only when Metric-2 is ROUGE-L.
    embed_model_2 : SentenceTransformer or None
        Embedding model used for Metric-2 when it is not ROUGE-L.
    texts_a : list of str
        Main captions.
    texts_b : list of str
        Paraphrase captions, aligned with `texts_a`.

    Returns
    -------
    m1_scores : list of float
        Metric-1 score for each pair.
    m2_scores : list of float
        Metric-2 score for each pair.

    Raises
    ------
    AssertionError
        If `texts_a` and `texts_b` differ in length.
    """
    n: int = len(texts_a)
    assert n == len(texts_b), (
        f"Length mismatch: texts_a={n} | texts_b={len(texts_b)}\n"
    )

    # Metric-1: cosine similarity from the first embedding model.
    with torch.inference_mode():
        embs = embed_model.encode(
            texts_a + texts_b,
            batch_size=BATCH_SIZE,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        # The first `n` rows embed the main captions; the remaining `n`
        # rows embed the paraphrases in the same order.
        embs_a = embs[:n]
        embs_b = embs[n:]
        m1_scores: List[float] = [
            max(
                0.0,
                min(1.0, float(torch.dot(embs_a[i], embs_b[i]).item())),
            )
            for i in range(n)
        ]

    # Metric-2: ROUGE-L or a second embedding model.
    if METRIC_2_MODEL_NAME == "ROUGE-L":
        m2_scores: List[float] = [
            max(
                0.0,
                min(1.0, scorer_obj.score(a, b)["rougeL"].fmeasure),
            )
            for a, b in zip(texts_a, texts_b)
        ]
    else:
        with torch.inference_mode():
            embs2 = embed_model_2.encode(
                texts_a + texts_b,
                batch_size=BATCH_SIZE,
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            embs2_a = embs2[:n]
            embs2_b = embs2[n:]
            m2_scores = [
                max(
                    0.0,
                    min(
                        1.0,
                        float(torch.dot(embs2_a[i], embs2_b[i]).item()),
                    ),
                )
                for i in range(n)
            ]

    return m1_scores, m2_scores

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
# Main Workflow
# ----------------------------------------------------------------------

def main() -> None:
    """Run Stage 2b end to end.

    This function reads the main and paraphrase caption files and checks
    that they have the same number of rows after empty image names are
    skipped. It then loads the metric models on the GPU (or the CPU if
    no GPU is available), computes the two similarity scores and their
    mean for every pair, and writes the per-pair scores to a CSV file.
    Finally, it prints a summary of each score distribution (mean,
    minimum, 5th percentile, median, 95th percentile, and maximum) and
    saves it as a text report.

    Raises
    ------
    ValueError
        If the two caption files contain different numbers of rows.
    ZeroDivisionError
        If the caption files contain no rows, because the report divides
        by the number of pairs.
    """

    # ------------------------------------------------------------------
    # 1. Load Caption Files
    # ------------------------------------------------------------------
    
    print(f"[INFO] Reading main captions from : {INPUT_MAIN_CSV}\n")
    main_images, main_captions = _read_caption_csv(path=INPUT_MAIN_CSV)

    print(
        f"[INFO] Reading paraphrase captions from: {INPUT_PARA_CSV}\n"
    )
    _, para_captions = _read_caption_csv(path=INPUT_PARA_CSV)

    if len(main_captions) != len(para_captions):
        raise ValueError(
            f"[ValueError] Row count mismatch: "
            f"main={len(main_captions)} | para={len(para_captions)}\n"
        )
    print(f"[INFO] Caption pairs to evaluate: {len(main_captions)}\n")
    
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 2. Load Metric Models
    # ------------------------------------------------------------------
    
    print(f"[INFO] Loading Metric-1 model: {METRIC_1_MODEL_NAME}\n")
    embed_model: SentenceTransformer = SentenceTransformer(
        model_name_or_path=METRIC_1_MODEL_NAME,
        device=str(device),
    )

    rouge_scorer_obj: Optional[rouge_scorer.RougeScorer] = None
    embed_model_2: Optional[SentenceTransformer] = None

    if METRIC_2_MODEL_NAME == "ROUGE-L":
        print("[INFO] Metric-2: ROUGE-L (no model to load)\n")
        rouge_scorer_obj = rouge_scorer.RougeScorer(
            rouge_types=["rougeL"],
            use_stemmer=False,
        )
    else:
        print(f"[INFO] Loading Metric-2 model: {METRIC_2_MODEL_NAME}\n")
        embed_model_2 = SentenceTransformer(
            model_name_or_path=METRIC_2_MODEL_NAME,
            device=str(device),
        )
    
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 3. Compute Similarity Scores
    # ------------------------------------------------------------------
    
    print("[INFO] Computing similarity scores ...\n")
    m1_scores, m2_scores = _compute_scores(
        embed_model=embed_model,
        scorer_obj=rouge_scorer_obj,
        embed_model_2=embed_model_2,
        texts_a=main_captions,
        texts_b=para_captions,
    )

    mean_scores: List[float] = [
        (m1 + m2) / 2.0 for m1, m2 in zip(m1_scores, m2_scores)
    ]
    
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 4. Write `OUTPUT_SIM_CSV`
    # ------------------------------------------------------------------
    
    _m2_col: str = (
        "rouge_l"
        if METRIC_2_MODEL_NAME == "ROUGE-L"
        else "cosine_similarity_2"
    )
    print(f"[INFO] Writing similarity CSV to: {OUTPUT_SIM_CSV}\n")
    with open(
        file=OUTPUT_SIM_CSV,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(
            f,
            quoting=csv.QUOTE_ALL,
        )
        writer.writerow(["image", "cosine_similarity", _m2_col, "mean"])
        for img, m1, m2, mean in zip(
            main_images, m1_scores, m2_scores, mean_scores
        ):
            writer.writerow(
                [img, f"{m1:.6f}", f"{m2:.6f}", f"{mean:.6f}"]
            )
    
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # 5. Build and Save TXT Report
    # ------------------------------------------------------------------
    
    _n: int = len(m1_scores)
    m1_sorted: List[float] = sorted(m1_scores)
    m2_sorted: List[float] = sorted(m2_scores)
    mean_sorted: List[float] = sorted(mean_scores)

    _m2_label: str = (
        "ROUGE-L F1       "
        if METRIC_2_MODEL_NAME == "ROUGE-L"
        else "Cosine Similarity"
    )

    _sep: str = "-" * 60
    _lines: List[str] = [
        "",
        _sep,
        "SIMILARITY REPORT",
        _sep,
        f"  Main CSV        : {INPUT_MAIN_CSV}",
        f"  Paraphrase CSV  : {INPUT_PARA_CSV}",
        f"  Metric-1 model  : {METRIC_1_MODEL_NAME}",
        f"  Metric-2        : {METRIC_2_MODEL_NAME}",
        f"  Caption pairs   : {_n}",
        _sep,
        "  Metric-1  Cosine Similarity  [paraphrase-mpnet-base-v2]",
        _sep,
        f"  Mean   : {sum(m1_sorted) / _n:.4f}",
        f"  Min    : {m1_sorted[0]:.4f}",
        f"  P05    : {_p(m1_sorted, 0.05):.4f}",
        f"  Median : {_p(m1_sorted, 0.50):.4f}",
        f"  P95    : {_p(m1_sorted, 0.95):.4f}",
        f"  Max    : {m1_sorted[-1]:.4f}",
        _sep,
        f"  Metric-2  {_m2_label}  [{METRIC_2_MODEL_NAME}]",
        _sep,
        f"  Mean   : {sum(m2_sorted) / _n:.4f}",
        f"  Min    : {m2_sorted[0]:.4f}",
        f"  P05    : {_p(m2_sorted, 0.05):.4f}",
        f"  Median : {_p(m2_sorted, 0.50):.4f}",
        f"  P95    : {_p(m2_sorted, 0.95):.4f}",
        f"  Max    : {m2_sorted[-1]:.4f}",
        _sep,
        "  Mean Score  (Metric-1 + Metric-2) / 2",
        _sep,
        f"  Mean   : {sum(mean_sorted) / _n:.4f}",
        f"  Min    : {mean_sorted[0]:.4f}",
        f"  P05    : {_p(mean_sorted, 0.05):.4f}",
        f"  Median : {_p(mean_sorted, 0.50):.4f}",
        f"  P95    : {_p(mean_sorted, 0.95):.4f}",
        f"  Max    : {mean_sorted[-1]:.4f}",
        f"{_sep}\n",
    ]

    report_str: str = "\n".join(_lines)
    print(report_str)

    print(
        f"[INFO] Writing similarity TXT report to: {OUTPUT_SIM_TXT}\n"
    )
    with open(
        file=OUTPUT_SIM_TXT,
        mode="w",
        encoding="utf-8",
    ) as f:
        f.write(report_str)
    
    # ------------------------------------------------------------------

# ----------------------------------------------------------------------

if __name__ == "__main__":

    # Report total wall-clock time as HH:MM:SS.ss.
    _t0: float = time.perf_counter()
    main()
    _elapsed: float = time.perf_counter() - _t0
    _h: int = int(_elapsed // 3600)
    _m: int = int((_elapsed % 3600) // 60)
    _s: float = _elapsed % 60
    print(
        f"[INFO] Total elapsed time: {_h:02d}:{_m:02d}:{_s:05.2f}\n"
    )
