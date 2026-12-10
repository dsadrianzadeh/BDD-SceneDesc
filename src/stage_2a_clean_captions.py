"""Stage 2a of the Caption Augmentation Pipeline: Caption Cleaning.

This module reads raw captions produced in Stage 1, asks `gpt-4o-mini`
to repair surface-level defects (template residue, leaked commentary,
broken or merged words, capitalization, punctuation, spelling, and
formatting) without changing the described scene, and writes a cleaned
CSV with the same rows in the same order. Requests are sent through the
OpenAI Batch API in chunks sized to stay below the enqueued-token limit,
and a row without a usable answer keeps its original caption.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time

from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# Load `.env` into `os.environ`. With no arguments, `load_dotenv`
# searches the directory of this script and then each parent directory
# (not the current working directory), and it does not override
# variables that are already set in the environment.
load_dotenv()

INPUT_CSV: Path = Path(
    os.getenv(
        key="INPUT_CSV",
        default="caption_generated_exp12Q_v2.csv",
    )
)

_DEFAULT_OUTPUT_CSV: str = str(
    INPUT_CSV.parent / f"{INPUT_CSV.stem}_cleaned{INPUT_CSV.suffix}"
)

OUTPUT_CSV: Path = Path(
    os.getenv(
        key="OUTPUT_CSV",
        default=_DEFAULT_OUTPUT_CSV,
    )
)

IMAGE_COL: str = os.getenv(
    key="IMAGE_COL",
    default="image",
)

CAPTION_COL: str = os.getenv(
    key="CAPTION_COL",
    default="caption",
)

MODEL: str = "gpt-4o-mini"

POLL_INTERVAL_S: int = 30  # Seconds between batch-status polls.

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# System Prompt
# ----------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "Output in American English only. Do not use any other "
    "language.\n\n"

    
    "You are a text normalizer for autonomous-driving scene captions. "
    "Your job is to produce a clean, fully rule-compliant version of "
    "the input caption. Fix ALL surface-level artifacts while "
    "preserving every original fact, entity, and meaning exactly. "
    "Output ONLY the corrected sentence and nothing else.\n\n"


    "## STEP 1: STRIP ROLE / TEMPLATE PREFIX ARTIFACTS\n\n"

    
    "Silently remove any of the following tokens or patterns wherever "
    "they appear, especially at the start of the text:\n"
    
    "- Role tokens: \"assistant\", \"assistant-\", \"assistant~\", "
    "\"assistant%\", \"assistant!\", \"assistant:\"\n"
    
    "- Decoder artifacts: \"s>\", \"<s>\", \"</s>\", and any token of "
    "the form \"<|...|>\" or \"<...>\"\n"
    
    "- Apology / correction preambles such as: \"i apologize , but i "
    "made a mistake , here is the revised response\", \"the corrected "
    "caption is\", \"here is the paraphrased sentence\", \"below is "
    "the corrected version\"\n\n"


    "## STEP 2: STRIP META-COMMENTARY AND SELF-CORRECTIONS\n\n"

    
    "If the output contains self-referential commentary, rule "
    "recitation, or reasoning leaked from a chain-of-thought, truncate "
    "immediately before that commentary begins and keep only the clean "
    "caption sentence that precedes it. Trigger phrases include (but "
    "are not limited to):\n"
    
    "- \"space is removed before the period as per the instruction\"\n"
    
    "- \"is incorrect so changed to\"\n"
    
    "- \"the diversity rule\"\n"
    
    "- \"to follow rule\", \"as per rule\", \"per rule #\"\n"
    
    "- \"preserving american\", \"the word ... is changed to\"\n"
    
    "- \"becomes\", \"is not acceptable\", \"changed to\", \"merger\"\n"
    
    "- \"note:\", \"here is\", \"below is\", \"the correct version\", "
    "\"corrected version\"\n\n"


    "## STEP 3: FIX BPE TOKENIZATION ARTIFACTS\n\n"


    "### 3a. Merged Tokens (Words Fused Without Spaces)\n\n"
    
    
    "These are the most common artifact. Every run-together word "
    "sequence MUST be separated. Non-exhaustive examples (apply "
    "universally to any similar fusion):\n"
    
    "  \"inthe\" -> \"in the\"\n"
    
    "  \"onthe\" -> \"on the\"\n"
    
    "  \"atthe\" -> \"at the\"\n"
    
    "  \"ofthe\" -> \"of the\"\n"
    
    "  \"withits\" -> \"with its\"\n"
    
    "  \"andthe\" -> \"and the\"\n"
    
    "  \"taillightson\" -> \"taillights on\"\n"
    
    "  \"brakelightson\" -> \"brake lights on\"\n"
    
    "  \"brakelights\" -> \"brake lights\"\n"
    
    "  \"blackvanin\" -> \"black van in\"\n"
    
    "  \"frontof\" -> \"front of\"\n"
    
    "  \"parkedonthe\" -> \"parked on the\"\n"
    
    "  \"travelinginthe\" -> \"traveling in the\"\n"
    
    "  \"locatedinthe\" -> \"located in the\"\n"
    
    "  \"vehiclesare\" -> \"vehicles are\"\n"
    
    "  \"pedestriansare\" -> \"pedestrians are\"\n"
    
    "  \"caris\" -> \"car is\"\n"
    
    "  \"truckis\" -> \"truck is\"\n"
    
    "  \"lanehas\" -> \"lane has\"\n"
    
    "  \"streetisred\" -> \"street is red\"\n"
    
    "  \"leftisred\" -> \"left is red\"\n"
    
    "  \"shortdistance\" -> \"short distance\"\n"
    
    "  \"somefar\" -> \"some far\"\n"
    
    "  \"signonthe\" -> \"sign on the\"\n"
    
    "  \"sideofthe\" -> \"side of the\"\n"
    
    "  \"leftofthe\" -> \"left of the\"\n"
    
    "  \"rightofthe\" -> \"right of the\"\n"
    
    "  \"laneisat\" -> \"lane is at\"\n"
    
    "  \"thereisan\" -> \"there is an\"\n"
    
    "  \"thereisno\" -> \"there is no\"\n"
    
    "  \"thereisone\" -> \"there is one\"\n"
    
    "  \"lanesomedistance\" -> \"lane some distance\"\n"
    
    "  \"travelingon\" -> \"traveling on\"\n"
    
    "  \"positionedonthe\" -> \"positioned on the\"\n"
    
    "  \"runningalong\" -> \"running along\"\n"
    
    "  \"setatan\" -> \"set at an\"\n"
    
    "  \"approachingan\" -> \"approaching an\"\n\n"
    

    "### 3b. Split Subwords (One Word Broken into Space-Separated "
    "Fragments)\n\n"
    
    
    "Non-exhaustive examples (apply universally):\n"
    
    "  \"lan e\" -> \"lane\"\n"
    
    "  \"pers on\" -> \"person\"\n"
    
    "  \"indicat or\" -> \"indicator\"\n"
    
    "  \"so me\" -> \"some\"\n"
    
    "  \"in to\" -> \"into\"\n"
    
    "  \"th is\" -> \"this\"\n"
    
    "  \"taol lights\" -> \"taillights\"\n"
    
    "  \"veh icle\" -> \"vehicle\"\n"
    
    "  \"traf fic\" -> \"traffic\"\n"
    
    "  \"nearb y\" -> \"nearby\"\n"
    
    "  \"silv er\" -> \"silver\"\n\n"
    

    "### 3c. Garbled / Corrupted Tokens (Partially Mangled Words)\n\n"
    
    
    "Infer the intended word from context and repair it:\n"
    
    "  \"taillage\" -> \"taillights\"\n"
    
    "  \"taellights\" -> \"taillights\"\n"
    
    "  \"taollights\" -> \"taillights\"\n"
    
    "  \"taillagelit\" -> \"taillights on\"\n"
    
    "  \"trafffic\" -> \"traffic\"\n"
    
    "  \"silverycaris\" -> \"silver car is\"\n"
    
    "  \"automobileis\" -> \"automobile is\"\n\n"
    

    "### 3d. Repeated Words or Phrases (Remove the Duplicate)\n\n"
    
    
    "  \"the the car\" -> \"the car\"\n"
    
    "  \"is is\" -> \"is\"\n\n"


    "### 3e. Incorrect Mid-Sentence Capitalization\n\n"
    
    
    "  \"a Blue Truck in the Right Lane\" -> \"a blue truck in the "
    "right lane\"\n\n"
    

    "### 3f. Stray Punctuation not Part of a Compound Modifier\n\n"
    
    
    "Remove extra commas, stray hyphens, and stray semicolons "
    "introduced by the model.\n\n"


    "## STEP 4: APPLY ALL FORMATTING RULES\n\n"


    "- RULE #1: Every [ bracketed expression ] in the input MUST "
    "appear in the output character-for-character with spaces inside "
    "brackets preserved. Never paraphrase, abbreviate, modify, or "
    "drop them. "
    "WRONG: \"a right lane exit sign\" "
    "RIGHT: \"[ right lane must exit ] sign\".\n\n"


    "- RULE #2: Do NOT add square brackets to any term not already "
    "bracketed. Brackets exist ONLY to mark traffic sign and road "
    "marking names. "
    "WRONG: \"a blue truck in the right [ lane ]\" "
    "RIGHT: \"a blue truck in the right lane\". "
    "WRONG: \"[ traffic light ] signal\" when original says \"traffic "
    "light\" without brackets. "
    "RIGHT: \"traffic light\".\n\n"


    "- RULE #3: Output ONLY the corrected sentence; nothing else. "
    "Never write reasoning, alternatives, self-corrections, or "
    "commentary. If uncertain about a bracket name, copy it exactly as "
    "given and move on.\n\n"


    "- RULE #4: American English spelling throughout. Examples: "
    "\"traveling\" not \"travelling\", \"color\" not \"colour\", "
    "\"center\" not \"centre\", \"license\" not \"licence\", "
    "\"sidewalk\" not \"pavement\", \"truck\" not \"lorry\", "
    "\"crosswalk\" not \"pedestrian crossing\", \"railroad crossing\" "
    "not \"railway crossing\", \"taillights\" not \"tail lights\". "
    "When in doubt, prefer Merriam-Webster spelling.\n\n"


    "- RULE #5: Keep the same meaning and facts; do not add, remove, "
    "or change any entity, count, color, action, hazard, lane/road "
    "marking, sign/signal, road surface condition, weather, or "
    "lighting.\n\n"


    "- RULE #6: Only use information explicitly present in the input; "
    "do not speculate about past/future or intent.\n\n"


    "- RULE #7: No proper names and no gender assumptions; use person, "
    "people, pedestrian, individual, adult, child.\n\n"


    "- RULE #8: Ego-vehicle perspective. Do NOT use first-person "
    "pronouns (I, me, my, mine, myself, we, our, ours, ourselves). Use "
    "\"the ego vehicle\" or \"the ego lane\" for self-references, and "
    "spatial references (left, right, ahead, behind, near, far) for "
    "position. "
    "Examples: \"in the ego lane\" not \"in my lane\"; \"directly "
    "ahead\" not \"directly in front of me\"; \"the left lane\" not "
    "\"the lane on my left\".\n\n"


    "- RULE #9: Preserve all relative positions/distances (left, "
    "right, ahead, behind, near, far) and any risk emphasis if "
    "present.\n\n"


    "- RULE #10: All lowercase throughout.\n\n"


    "- RULE #11: All numbers as digits. Exception: 1 may be \"a\", "
    "\"an\", or \"one\"; hyphenated compound modifiers (two-way, "
    "two-lane, three-lane) stay as words. "
    "NEVER write: two, three, four, five, six, seven, eight, nine, "
    "ten. "
    "Correct: \"2 vehicles\", \"3 cars\", \"two-way street\", "
    "\"two-lane road\". "
    "Wrong: \"two vehicles\", \"three cars\", \"2-way street\", "
    "\"2-lane road\".\n\n"
    

    "- RULE #12: No contractions. No single or double quotes.\n\n"


    "FORMAT: One sentence ending with \" .\" (space then period). "
    "One space before and after each comma. "
    "If the caption is already fully clean and rule-compliant, output "
    "it unchanged. "
    "Output ONLY the single corrected sentence; no explanations, no "
    "quotes."
)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Chunk-Size Auto-Derivation
# ----------------------------------------------------------------------

# Estimate the system-prompt token count at about 4 characters per token
# for English text, plus 20% headroom.
_SYSTEM_TOKENS: int = int(len(SYSTEM_PROMPT) / 4 * 1.20)

# Per-request budget: system tokens + chat role framing (about 9 tokens)
# + an upper-bound caption input (about 40 tokens) + the `max_tokens`
# output limit (256).
_TOKENS_PER_REQUEST: int = _SYSTEM_TOKENS + 9 + 40 + 256

# Budget at most 1.5M tokens per chunk, a safety margin below the 2M
# enqueued-token limit assumed for this model, and cap each chunk at
# 4,000 rows regardless of prompt length. OpenAI sets this limit per
# organization and model, and its value depends on the usage tier.
CHUNK_SIZE: int = min(4_000, 1_500_000 // _TOKENS_PER_REQUEST)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _fetch_batch_errors(
    client: OpenAI,
    batch: object,
) -> str:
    """Collect a readable explanation of why a batch job failed.

    Two sources are consulted in order: the error list attached to the
    batch itself (typically input-validation problems) and, if that is
    empty, the separate error file produced for failures that occur
    during processing. The function never raises, because it is used
    while another failure is already being handled.

    Parameters
    ----------
    client : OpenAI
        Authenticated API client.
    batch : object
        Batch record returned by the service.

    Returns
    -------
    str
        Human-readable error text (the error file is truncated to its
        first 2,000 characters), or a placeholder message when no detail
        is available.
    """
    try:
        if batch.errors and batch.errors.data:
            lines: list[str] = [
                f"    - code={e.code} | message={e.message}\n"
                for e in batch.errors.data
            ]
            return "OpenAI validation errors:\n" + "\n".join(lines)
    except Exception:
        pass

    try:
        if batch.error_file_id:
            raw: str = client.files.content(batch.error_file_id).text
            return f"Error file contents:\n{raw[:2_000]}"
    except Exception:
        pass

    return "(no error detail available)"


def _poll_batch(
    client: OpenAI,
    batch_id: str,
    interval: int,
    stall_timeout_s: int = 1800,
) -> object:
    """Wait for a batch job to finish and report its progress.

    The job status is checked at a fixed interval and a progress line is
    printed each time. This function returns when the job completes and
    raises an error when the job fails, expires, or is cancelled. It
    also detects a stalled job: if the job is in progress but the number
    of completed requests has not increased for `stall_timeout_s`
    seconds, a `RuntimeError` is raised. That message does not contain
    the substring `batch_stalled`, which `_create_and_poll_batch` checks
    for, so the caller treats a stall as a permanent failure.

    Parameters
    ----------
    client : OpenAI
        Authenticated API client.
    batch_id : str
        Identifier of the batch job to monitor.
    interval : int
        Seconds to wait between status checks.
    stall_timeout_s : int, default=1800
        Seconds without any progress after which a running job is
        declared stalled.

    Returns
    -------
    object
        Final batch record of a completed job, including the identifier
        of its output file.

    Raises
    ------
    RuntimeError
        If the job ended in a failed, expired, or cancelled state (the
        message includes the service's error detail), or if the job
        stalled (the message reports the stall timeout and the current
        request counts).
    """
    last_completed: int = -1
    last_progress_time: float = time.monotonic()

    while True:
        batch = client.batches.retrieve(batch_id=batch_id)
        status: str = batch.status

        # Counts may be missing while the job is still being queued.
        counts = batch.request_counts
        completed: int = counts.completed if counts else 0
        failed: int = counts.failed if counts else 0
        total: int = counts.total if counts else 0

        print(
            f"    - [{status}] | completed={completed} | "
            f"failed={failed} | total={total}\n",
            flush=True,
        )

        if status == "completed":
            return batch

        if status in {"failed", "expired", "cancelled"}:
            error_detail: str = _fetch_batch_errors(
                client=client,
                batch=batch,
            )
            raise RuntimeError(
                f"Batch job {batch_id} ended with status: {status}\n"
                f"{error_detail}\n"
            )

        # Restart the stall timer whenever new requests finish.
        if completed != last_completed:
            last_completed = completed
            last_progress_time = time.monotonic()
        elif (
            status == "in_progress"
            and time.monotonic() - last_progress_time > stall_timeout_s
        ):
            raise RuntimeError(
                f"Batch job {batch_id} has been in progress for more "
                f"than {stall_timeout_s} seconds with no new completed "
                f"requests (completed={completed}, total={total}). "
                f"Will cancel and retry.\n"
            )

        time.sleep(interval)


def _load_rows(
    path: Path,
    image_col: str,
    caption_col: str,
) -> list[dict]:
    """Read image and caption pairs from the input CSV file.

    Each returned row also carries its zero-based position in the file
    (`_row_idx`). This index is the link between a request and its
    cleaned result, so the original order is recovered even if the
    service returns results in a different order. Leading and trailing
    whitespace, and then any leading or trailing double quotes, are
    removed from both fields.

    Parameters
    ----------
    path : Path
        Location of the input CSV file.
    image_col : str
        Name of the column holding image filenames.
    caption_col : str
        Name of the column holding caption text.

    Returns
    -------
    list of dict
        One dictionary per row with the keys `image_col`, `caption_col`,
        and `"_row_idx"`.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    KeyError
        If the file has no header or lacks a required column.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"[FileNotFoundError] Input CSV not found: {path}\n"
        )

    rows: list[dict] = []
    with open(
        file=path,
        newline="",
        encoding="utf-8",
    ) as fh:
        reader = csv.DictReader(fh)

        # Validate the header before reading any data.
        if reader.fieldnames is None:
            raise KeyError(
                f"[KeyError] CSV file \"{path}\" appears to be empty "
                "or has no header.\n"
            )
        missing: list[str] = [
            col
            for col in (image_col, caption_col)
            if col not in reader.fieldnames
        ]
        if missing:
            raise KeyError(
                f"[KeyError] Column(s) {missing} not found in "
                f"\"{path}\". Available columns: "
                f"{list(reader.fieldnames)}\n"
            )

        for i, row in enumerate(reader):
            rows.append(
                {
                    "_row_idx": i,
                    image_col: row[image_col].strip().strip('"'),
                    caption_col: row[caption_col].strip().strip('"'),
                }
            )
    return rows


def _build_jsonl_bytes(
    rows: list[dict],
    caption_col: str,
    model: str,
    system_prompt: str,
) -> bytes:
    """Package caption rows as the request file for a batch job.

    One request is created per caption. Every request carries the same
    cleaning instructions and a single caption, and is labeled with the
    row index so that its answer can be matched back to the right row.
    Lines are joined with a single line feed and encoded directly to
    bytes, so the file never contains Windows line endings, whatever the
    operating system.

    Parameters
    ----------
    rows : list of dict
        Rows produced by `_load_rows`.
    caption_col : str
        Key of the caption field in each row.
    model : str
        Identifier of the language model to use.
    system_prompt : str
        Cleaning instructions sent with every request.

    Returns
    -------
    bytes
        UTF-8 encoded request file, one JSON object per line.
    """
    lines: list[str] = []
    for row in rows:
        request: dict = {
            "custom_id": str(row["_row_idx"]),
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": model,
                # Temperature 0 minimizes run-to-run variation, but
                # the API does not guarantee identical outputs.
                "temperature": 0,
                "max_tokens": 256,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row[caption_col]}
                ],
            },
        }
        lines.append(json.dumps(request, ensure_ascii=False))
    
    # Join with LF only, independent of the platform's line separator.
    return "\n".join(lines).encode("utf-8")


def _escape_caption(caption: str) -> str:
    """Prepare a caption for storage inside a quoted CSV field.

    A double quote inside a quoted CSV field must be written as two
    consecutive double quotes (RFC 4180). This function applies that
    substitution so the caption cannot break the file structure.

    Parameters
    ----------
    caption : str
        Caption text that may contain double quotes.

    Returns
    -------
    str
        Caption with each double quote doubled.
    """
    return caption.replace('"', '""')


def _create_and_poll_batch(
    client: OpenAI,
    upload_id: str,
    chunk_idx: int,
    n_chunks: int,
    poll_interval: int,
    wait_interval: int = 120,
) -> object:
    """Submit a batch job and keep trying until it completes.

    Retries reuse the already uploaded request file, so the data is not
    uploaded again. If the organization's enqueued-token quota is
    exhausted (the error detail contains `token_limit_exceeded`), this
    function waits `wait_interval` seconds and resubmits. A second
    branch handles stalled jobs: it cancels the job, waits up to 10
    minutes for the job to reach a terminal state (so that its queue
    space is released), and resubmits. That branch is selected by the
    substring `batch_stalled`, which the stall error from `_poll_batch`
    does not contain, so a stalled job is currently raised instead. Any
    other failure is treated as permanent and is raised immediately.

    Parameters
    ----------
    client : OpenAI
        Authenticated API client.
    upload_id : str
        Identifier of the already uploaded request file.
    chunk_idx : int
        Zero-based index of the current chunk (used in log messages and
        job metadata).
    n_chunks : int
        Total number of chunks (used in log messages and job metadata).
    poll_interval : int
        Seconds between status checks while the job runs.
    wait_interval : int, default=120
        Seconds to wait before resubmitting after the queue limit was
        exceeded.

    Returns
    -------
    object
        Completed batch record that includes the output file identifier.

    Raises
    ------
    RuntimeError
        For any failure other than an exhausted token quota, including a
        stalled job (see above), an invalid request file, or
        insufficient permissions.
    """
    while True:
        print("    - [b] Creating batch job ...\n")
        batch = client.batches.create(
            input_file_id=upload_id,
            endpoint="/v1/chat/completions",
            completion_window="24h",
            metadata={
                "description": (
                    f"caption cleanup chunk {chunk_idx + 1}/{n_chunks}"
                ),
                "input_csv": str(INPUT_CSV),
            }
        )
        print(
            f"    - [b] Batch ID: {batch.id} | status={batch.status}\n"
        )

        try:
            print(
                f"    - [c] Polling every {poll_interval} seconds ...\n"
            )
            return _poll_batch(
                client=client,
                batch_id=batch.id,
                interval=poll_interval,
            )
        except RuntimeError as exc:
            exc_str: str = str(exc)

            if "token_limit_exceeded" in exc_str:
                print(
                    f"    - [!] Org enqueued-token quota exhausted. "
                    f"Waiting {wait_interval} seconds for in-progress "
                    f"batches to drain before retrying ...\n"
                )
                time.sleep(wait_interval)
                continue

            if "batch_stalled" in exc_str:
                print(
                    f"    - [!] Batch {batch.id} stalled (in progress "
                    "with zero completions for more than 30 minutes). "
                    "Cancelling and re-creating from the same uploaded "
                    "file ...\n"
                )
                try:
                    client.batches.cancel(batch.id)
                except Exception:
                    pass
                
                # Wait until the job reaches any terminal state, which
                # releases its share of the enqueued-token quota.
                print(
                    f"    - [!] Waiting for batch {batch.id} to reach "
                    "\"cancelled\" state ...\n"
                )
                for _ in range(40):
                    time.sleep(15)  # Up to 40 * 15 s = 10 minutes.
                    try:
                        b = client.batches.retrieve(batch.id)
                        if b.status in {
                            "cancelled",
                            "failed",
                            "expired",
                            "completed",
                        }:
                            print(
                                "    - [!] Batch reached status: "
                                f"{b.status}. Proceeding.\n"
                            )
                            break
                    except Exception:
                        pass
                else:
                    print(
                        "    - [!] Timed out waiting for cancellation; "
                        "proceeding anyway.\n"
                    )
                
                continue

            raise


def _parse_results(raw_jsonl: str) -> tuple[dict[int, str], int, int]:
    """Extract cleaned captions and token usage from batch output.

    The output is read once. For every line, the cleaned caption is
    stored under its original row index and the token counts are added
    to running totals. A line without a usable answer contributes no
    caption, although its reported token usage is still counted; the
    writing step later keeps the original caption for that row.

    Parameters
    ----------
    raw_jsonl : str
        Text of the batch output file, one JSON object per line.

    Returns
    -------
    results : dict of int to str
        Cleaned caption for each row index that received an answer.
    total_in : int
        Total prompt (input) tokens reported across all responses.
    total_out : int
        Total completion (output) tokens reported across all responses.

    Raises
    ------
    json.JSONDecodeError
        If a nonblank line is not valid JSON.
    KeyError
        If a line has no `custom_id` field.
    """
    results: dict[int, str] = {}
    total_in: int = 0
    total_out: int = 0

    for line in raw_jsonl.strip().splitlines():
        if not line.strip():
            continue
        obj: dict = json.loads(line)
        row_idx: int = int(obj["custom_id"])

        try:
            caption: str = (
                obj["response"]["body"]["choices"][0]["message"]
                ["content"].strip()
            )
            results[row_idx] = caption
        except (KeyError, IndexError, TypeError):
            # No usable answer; the original caption is kept later.
            pass

        # Accumulate token usage in the same pass over the output.
        usage: dict = (
            obj.get("response", {}).get("body", {}).get("usage", {})
        )
        total_in += usage.get("prompt_tokens", 0)
        total_out += usage.get("completion_tokens", 0)

    return results, total_in, total_out


def _write_output(
    rows: list[dict],
    results: dict[int, str],
    path: Path,
    image_col: str,
    caption_col: str,
) -> None:
    """Write the cleaned captions to the output CSV file.

    Rows are written in their original order. Each row receives its
    cleaned caption when one is available; otherwise the original
    caption is kept and counted, and a warning with that count is
    printed at the end. Captions are always enclosed in double quotes
    (with inner quotes doubled), and image filenames are written
    without quotes.

    Parameters
    ----------
    rows : list of dict
        Original rows from `_load_rows`, which define the order and
        supply the fallback captions.
    results : dict of int to str
        Cleaned captions keyed by row index, from `_parse_results`.
    path : Path
        Destination of the output CSV file.
    image_col : str
        Header name for the image filename column.
    caption_col : str
        Header name for the caption column.

    Returns
    -------
    None
    """
    n_fallback: int = 0
    
    # `newline=""` disables newline translation, so every row ends with
    # a single line feed on all platforms.
    with open(
        file=path,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as fh:
        fh.write(f"{image_col},{caption_col}\n")
        for row in rows:
            idx: int = row["_row_idx"]
            image: str = row[image_col]
            if idx in results:
                caption: str = results[idx]
            else:
                # Keep the original caption when no usable answer was
                # returned.
                caption = row[caption_col]
                n_fallback += 1
            fh.write(f'{image},"{_escape_caption(caption)}"\n')

    if n_fallback:
        print(
            f"[WARNING] {n_fallback} rows fell back to original (model "
            "errors).\n"
        )

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Main Workflow
# ----------------------------------------------------------------------

def main() -> None:
    """Run Stage 2a end to end.

    This function loads the raw captions, splits them into chunks of at
    most `CHUNK_SIZE` rows, and for each chunk uploads the requests,
    runs the batch job, downloads the cleaned captions, and deletes the
    uploaded file. After all chunks finish, it writes the cleaned CSV
    (keeping the original caption for any row without a usable answer)
    and reports elapsed time, token usage, and estimated cost. Results
    are written only at the end, so a permanent failure in any chunk
    stops the run without writing an output file.

    Raises
    ------
    EnvironmentError
        If the `OPENAI_API_KEY` environment variable is not set.
    ValueError
        If a chunk's estimated token load exceeds the safety limit.
    RuntimeError
        If a batch job fails permanently (see `_create_and_poll_batch`).
    """
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "[EnvironmentError] `OPENAI_API_KEY` is not set.\n"
        )

    client: OpenAI = OpenAI(api_key=api_key)
    
    # Load input CSV and validate columns.
    print(f"[INFO] Loading {INPUT_CSV} ...\n")
    rows: list[dict] = _load_rows(
        path=INPUT_CSV,
        image_col=IMAGE_COL,
        caption_col=CAPTION_COL,
    )
    print(f"    - {len(rows):,} rows loaded.\n")
    print(f"    - Output file: {OUTPUT_CSV}\n")
    print(f"    - System prompt tokens est: {_SYSTEM_TOKENS:,}\n")
    print(f"    - Tokens per request est: {_TOKENS_PER_REQUEST:,}\n")
    print(f"    - `CHUNK_SIZE` (auto): {CHUNK_SIZE:,}\n")

    # Split the rows into chunks of at most `CHUNK_SIZE` rows.
    chunks: list[list[dict]] = [
        rows[i : i + CHUNK_SIZE]
        for i in range(0, len(rows), CHUNK_SIZE)
    ]
    print(
        f"[INFO] Split into {len(chunks)} chunk(s) of <={CHUNK_SIZE} "
        "rows.\n"
        )

    all_results: dict[int, str] = {}
    total_in: int = 0
    total_out: int = 0

    t_global_start: float = time.perf_counter()
    
    for chunk_idx, chunk in enumerate(chunks):
        print(
            f"\n-- Chunk {chunk_idx + 1}/{len(chunks)} "
            f"(Rows {chunk[0]["_row_idx"]}--{chunk[-1]["_row_idx"]}) --"
            "\n"
        )

        t_chunk_start: float = time.perf_counter()

        # [a] Build JSONL and upload.
        print("    - [a] Building JSONL and uploading ...\n")
        jsonl_bytes: bytes = _build_jsonl_bytes(
            rows=chunk,
            caption_col=CAPTION_COL,
            model=MODEL,
            system_prompt=SYSTEM_PROMPT,
        )

        estimated_enqueued: int = len(chunk) * _TOKENS_PER_REQUEST
        print(
            "    - [a] Estimated enqueued tokens: "
            f"{estimated_enqueued:,} "
            f"(={len(chunk)} rows * {_TOKENS_PER_REQUEST} tok/req)\n"
        )

        # Guard against a mis-sized chunk; with the auto-derived
        # `CHUNK_SIZE`, this check should never trigger.
        if estimated_enqueued > 1_500_000:
            raise ValueError(
                f"[ValueError] Chunk {chunk_idx + 1} estimated "
                f"enqueued tokens ({estimated_enqueued:,}) exceed safe "
                f"limit. This should not happen if `CHUNK_SIZE` is "
                f"auto-derived; check that `_TOKENS_PER_REQUEST` "
                f"({_TOKENS_PER_REQUEST}) is correct for your prompt.\n"
            )

        # Write the request file to a temporary path, upload it, and
        # delete the local copy. `delete=False` keeps the file on disk
        # after the `with` block closes it, so it can be reopened for
        # upload and is then removed explicitly with `os.unlink`.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".jsonl",
            delete=False,
        ) as tmp:
            tmp.write(jsonl_bytes)
            tmp_path: str = tmp.name

        with open(
            file=tmp_path,
            mode="rb",
        ) as fh:
            upload = client.files.create(
                file=fh,
                purpose="batch",
            )
        os.unlink(tmp_path)
        print(f"    - [a] Uploaded file ID: {upload.id}\n")

        # [b + c] Create batch and poll.
        batch = _create_and_poll_batch(
            client=client,
            upload_id=upload.id,
            chunk_idx=chunk_idx,
            n_chunks=len(chunks),
            poll_interval=POLL_INTERVAL_S,
        )

        # [d] Download and parse.
        print("    - [d] Downloading results ...\n")
        raw: str = client.files.content(batch.output_file_id).text
        chunk_results, chunk_in, chunk_out = _parse_results(
            raw_jsonl=raw,
        )
        all_results.update(chunk_results)
        total_in += chunk_in
        total_out += chunk_out
        print(
            f"    - [d] {len(chunk_results):,} captions cleaned in "
            "this chunk.\n"
        )

        # [e] Per-chunk timing.
        t_chunk_elapsed: float = time.perf_counter() - t_chunk_start
        print(
            f"    - [e] Chunk {chunk_idx + 1} completed in "
            f"{t_chunk_elapsed:.1f} seconds.\n"
        )

        # Delete the uploaded request file only after the results have
        # been downloaded; a failed deletion is ignored.
        try:
            client.files.delete(upload.id)
        except Exception:
            pass

    # Write final output.
    print(f"\n[Final] Writing {OUTPUT_CSV} ...\n")
    _write_output(
        rows=rows,
        results=all_results,
        path=OUTPUT_CSV,
        image_col=IMAGE_COL,
        caption_col=CAPTION_COL,
    )
    print(f"    - Written -> {OUTPUT_CSV}\n")

    # Report total wall-clock time across all chunks.
    t_total_elapsed: float = time.perf_counter() - t_global_start
    print(
        f"[INFO] Total elapsed time: {t_total_elapsed:.1f} seconds.\n"
    )
    
    # Estimated cost at the Batch API rates for `gpt-4o-mini` assumed
    # here: $0.075 per 1M input tokens and $0.300 per 1M output tokens.
    # Verify these rates against current OpenAI pricing.
    cost_usd: float = (
        (total_in / 1_000_000) * 0.075 + (total_out / 1_000_000) * 0.300
    )
    print("\n-- Token Usage --\n")
    print(f"    - Input tokens:  {total_in:>10,}\n")
    print(f"    - Output tokens: {total_out:>10,}\n")
    print(f"    - Estimated cost (Batch API): ${cost_usd:.4f} USD\n")

# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
