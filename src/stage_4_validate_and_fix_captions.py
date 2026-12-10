"""Stage 4 of the Caption Augmentation Pipeline: Caption Validation and
Repair.

This module reads the original captions (`INPUT_ORIGINAL`) and a file of
ranked paraphrases (`INPUT_PARAPHRASE`), applies normalization fixes to
every paraphrase, and logs every paraphrase that violates one of the
rules below. The two files are paired by row position. The fixed
captions are written to `OUTPUT_FIXED`, and the flags are written to
`LOG_FILE` and to the console.

The following rules are enforced:

1.  Terminal period: the caption ends with exactly ` .`, and interior
    periods become ` ; `.
2.  Punctuation spacing: commas (and `!`, `?`, `:`, and `;`) have
    exactly one space on each side.
3.  Bracket fidelity: when the original contains `[ expr ]` tokens, the
    paraphrase must contain the same ones (flagged, not fixed).
4.  No double quotes inside captions.
5.  Short or empty captions are flagged (fewer than 4 characters of
    content before the terminal period).
6.  All captions are lowercased.
7.  The word "amber" must be kept when the original contains it
    (flagged, not fixed).
8.  Spurious square brackets are removed silently when the original
    contains no bracket expression at all.
9.  Hyphens are normalized: no spaces around hyphens (`word1-word2`).
10. Spacing is normalized: exactly one space between any two tokens.
"""

import csv
import logging
import re

from pathlib import Path

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# Paths are relative to the current working directory, not to the
# directory of this script.
INPUT_ORIGINAL: str = "./captions.csv"
INPUT_PARAPHRASE: str = "./csv_s3/captions_r3_s3.csv"
OUTPUT_FIXED: str = "./captions_r3_s4.csv"
LOG_FILE: str = "./stage_4_r3_flags.log"

# Matches a square-bracket expression with any inner spacing (e.g.,
# "[ stop sign ]" or "[stop sign]") and captures its stripped content.
_BRACKET_EXPR_RE: re.Pattern[str] = re.compile(r"\[\s*(.+?)\s*\]")

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Logging Setup
# ----------------------------------------------------------------------

# This configuration runs at import time, so `LOG_FILE` is opened (and
# truncated) as soon as the module is imported.
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            filename=LOG_FILE,
            mode="w",
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger: logging.Logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------


def _normalize_spaces(text: str) -> str:
    """Collapse runs of spaces to a single space and strip both ends.

    Only space characters are collapsed; tabs and newlines inside the
    text are left in place, although `strip` removes them at the ends.

    Parameters
    ----------
    text : str
        Input string.

    Returns
    -------
    str
        String with each run of two or more spaces replaced by one space
        and with leading and trailing whitespace removed.
    """
    return re.sub(r" {2,}", " ", text).strip()


def _normalize_hyphens(text: str) -> str:
    """Remove the spaces around hyphens so that hyphenated words are
    compact.

    This function converts `word1 - word2`, `word1- word2`, and
    `word1 -word2` to `word1-word2`. Every hyphen in the caption is
    affected, not only those inside known compound words.

    Parameters
    ----------
    text : str
        Caption string.

    Returns
    -------
    str
        Caption with normalized hyphen spacing.
    """

    # Collapse any whitespace-hyphen-whitespace sequence to a bare
    # hyphen.
    text = re.sub(r"\s*-\s*", "-", text)
    return text


def _normalize_punctuation_spacing(text: str) -> str:
    """Normalize the spacing around punctuation marks.

    The following steps are applied in order:

    1. Strip leading and trailing whitespace and collapse runs of
       spaces.
    2. Detach every period from the characters on both sides of it
       (`word.` -> `word .`).
    3. Replace every interior ` .` token with ` ; ` and drop the final
       one, if any.
    4. Ensure that `!`, `?`, `:`, `;`, and `,` each have exactly one
       space before and after.
    5. Collapse runs of spaces again.
    6. Strip any trailing `!`, `?`, `:`, `;`, `,`, or `.` characters.
    7. Append the canonical terminal ` .`.

    Because every period is treated as a sentence boundary, a decimal
    number such as `2.5` becomes `2 ; 5`.

    Parameters
    ----------
    text : str
        Raw caption string.

    Returns
    -------
    str
        Normalized caption ending with ` .`.
    """
    text = text.strip()
    text = _normalize_spaces(text=text)

    # Detach periods glued to the characters on either side.
    text = re.sub(
        pattern=r"\.(?=\S)",
        repl=". ",
        string=text,
    )
    text = re.sub(
        pattern=r"(?<=\S)\.",
        repl=" .",
        string=text,
    )
    text = _normalize_spaces(text=text)

    # Replace interior " ." tokens with " ; "; the final period is
    # dropped here and appended again at the end.
    tokens: list[str] = text.split(sep=" .")
    if len(tokens) > 1:
        interior: str = " ; ".join(t.strip() for t in tokens[:-1])
        terminal: str = tokens[-1].strip()
        text = (interior + " ; " + terminal) if terminal else interior
    # Normally no period remains in `text` at this point; the terminal
    # period is appended at the end.

    # Ensure punctuation marks have exactly one space before and after.
    text = re.sub(
        pattern=r"(?<=\S)([!?:;,])",
        repl=r" \1",
        string=text,
    )
    text = re.sub(
        pattern=r"([!?:;,])(?=\S)",
        repl=r"\1 ",
        string=text,
    )

    text = _normalize_spaces(text=text)

    # Strip any stray trailing punctuation before appending the
    # canonical " .".
    text = text.rstrip(" !?:;,.")

    return text.strip() + " ."


def _normalize_brackets(text: str) -> str:
    """Normalize bracket-delimited expressions to `[ name ]`.

    This function converts every round (`()`) and curly (`{}`) bracket
    in the caption to a square bracket, whether or not it encloses a
    sign or marking name, and then ensures exactly one space after `[`
    and one space before `]`.

    Parameters
    ----------
    text : str
        Caption string.

    Returns
    -------
    str
        Caption with normalized bracket-delimited expressions.
    """

    # Convert all bracket types to square brackets.
    text = text.replace("(", "[").replace(")", "]")
    text = text.replace("{", "[").replace("}", "]")

    # Normalize the inner spacing to `[ content ]`.
    text = re.sub(
        pattern=r"\[\s*(.+?)\s*\]",
        repl=lambda m: f"[ {m.group(1).strip()} ]",
        string=text,
    )
    return text


def _remove_spurious_brackets(
    para_text: str,
    orig_has_brackets: bool,
) -> str:
    """Remove square brackets from a paraphrase when the original has
    none.

    If the original caption contains no square-bracket expression at
    all, every `[ content ]` in the paraphrase is replaced by its
    content and the spacing is normalized; no flag is raised (Rule 8).
    If the original has at least one bracket expression, the paraphrase
    is returned unchanged, and any extra brackets are left to the Rule 3
    check in `_validate_row`.

    In `_fix_caption`, this function runs before `_normalize_brackets`,
    so round and curly brackets have not yet been converted and are not
    removed here.

    Parameters
    ----------
    para_text : str
        Normalized paraphrase caption.
    orig_has_brackets : bool
        True if the original caption contains at least one `[ ... ]`
        expression.

    Returns
    -------
    str
        Paraphrase with spurious brackets removed when applicable.
    """
    if orig_has_brackets:

        # The original has brackets, so keep the paraphrase brackets.
        return para_text

    # The original has no brackets, so replace every "[ content ]" in
    # the paraphrase with "content".
    text: str = re.sub(
        pattern=r"\[\s*(.+?)\s*\]",
        repl=r"\1",
        string=para_text,
    )
    return _normalize_spaces(text)


def _remove_double_quotes(text: str) -> str:
    """Remove all double-quote characters from a caption.

    Parameters
    ----------
    text : str
        Caption string.

    Returns
    -------
    str
        Caption with double quotes removed.
    """
    return text.replace('"', "")


def _extract_bracket_expressions(text: str) -> list[str]:
    """Extract all square-bracket expressions from a caption.

    Square brackets with any inner spacing are matched, so this function
    works on both normalized and raw captions.

    Parameters
    ----------
    text : str
        Caption string.

    Returns
    -------
    list of str
        Contents of all bracket expressions, stripped, lowercased, and
        sorted.
    """
    return sorted(
        m.strip().lower()
        for m in _BRACKET_EXPR_RE.findall(string=text)
    )


def _fix_caption(
    raw: str,
    orig_has_brackets: bool,
) -> str:
    """Apply the full normalization pipeline to a single caption.

    The steps are applied in the following order:

    1. Strip whitespace and lowercase (Rule 6).
    2. Remove double quotes (Rule 4).
    3. Normalize hyphen spacing (Rule 9).
    4. Normalize punctuation spacing and the terminal period (Rules 1,
       2, and 10).
    5. Remove spurious square brackets (Rule 8). This step runs after
       step 4, so the bracket contents are already clean.
    6. Normalize bracket formatting, including the conversion of round
       and curly brackets (Rule 3).
    7. Normalize spacing a final time (Rule 10).
    8. If the result no longer ends with ` .`, run step 4 again.

    The bracket steps (5 and 6) run after all other corrections, so the
    Rule 3 check in `_validate_row` sees the final bracket text.

    Parameters
    ----------
    raw : str
        Raw caption string as read from the CSV file.
    orig_has_brackets : bool
        Whether the corresponding original caption contains any
        `[ ... ]` expression.

    Returns
    -------
    str
        Fully normalized caption.
    """
    text: str = raw.strip()
    text = text.lower()  # Rule 6.
    text = _remove_double_quotes(text=text)  # Rule 4.
    text = _normalize_hyphens(text=text)  # Rule 9.
    text = _normalize_punctuation_spacing(text=text)  # Rules 1, 2, and
                                                      # 10.
    text = _remove_spurious_brackets(
        para_text=text,
        orig_has_brackets=orig_has_brackets,
    )  # Rule 8.
    text = _normalize_brackets(text=text)  # Rule 3 (format).
    text = _normalize_spaces(text=text)  # Rule 10 (final pass).

    # Re-run punctuation normalization in the edge case where a bracket
    # change altered the trailing text and removed the terminal " .".
    if not text.endswith(" ."):
        text = _normalize_punctuation_spacing(text=text)
    return text


def _load_csv(filepath: str) -> list[dict[str, str]]:
    """Load a CSV file into a list of row dictionaries.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    list of dict of str to str
        One dictionary per data row, keyed by the CSV column headers.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    path: Path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(
            f"[FileNotFoundError] File not found: {filepath}\n"
        )

    rows: list[dict[str, str]] = []
    with path.open(
        newline="",
        encoding="utf-8",
    ) as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append(dict(row))
    return rows


def _validate_row(
    idx: int,
    orig_row: dict[str, str],
    para_row: dict[str, str],
    fixed: str,
    orig_has_brackets: bool,
) -> None:
    """Run all validation checks for one caption row and log any flags.

    The checks run in the following order, and each failure is logged as
    a warning:

    1. Rule 5: the caption content (without the terminal period) is
       nonempty and at least 4 characters long.
    2. Rule 7: if the original contains the substring "amber", the
       paraphrase must contain it too. Because this is a substring
       check, a word such as "chamber" also satisfies it.
    3. Rule 3: the sorted bracket expressions of the original and the
       paraphrase must match. This check runs only when
       `orig_has_brackets` is True.

    The bracket check runs last and compares the fully normalized
    paraphrase with the original caption as read from the file.

    Parameters
    ----------
    idx : int
        Zero-based row index. The logged row number is `idx + 2`, which
        is the line number in the CSV file when the header is line 1 and
        each row occupies one line.
    orig_row : dict of str to str
        Row from the original captions CSV.
    para_row : dict of str to str
        Row from the paraphrased captions CSV.
    fixed : str
        Fully normalized paraphrase caption.
    orig_has_brackets : bool
        Whether the original caption has `[ ... ]` expressions. When
        False, bracket mismatches are not flagged.

    Returns
    -------
    None
    """
    row_num: int = idx + 2  # Header line plus 1-based numbering.
    image_id: str = para_row.get("image", "")
    orig_caption: str = orig_row.get("caption", "")

    # Rule 5: Flag short or empty captions.
    content: str = fixed.rstrip(" .").strip()
    if not content or len(content) < 4:
        logger.warning(
            (
                "FLAG [Rule 5 - Short/Empty Caption] | image: %s | "
                "row: %d | caption: %r"
            ),
            image_id,
            row_num,
            fixed,
        )

    # Rule 7: Flag a missing "amber" when the original contains it.
    if "amber" in orig_caption.lower() and "amber" not in fixed.lower():
        logger.warning(
            (
                "FLAG [Rule 7 - Missing 'amber'] | image: %s | row: %d "
                "| original: %r | paraphrase: %r"
            ),
            image_id,
            row_num,
            orig_caption,
            fixed,
        )

    # Rule 3: Check bracket consistency when the original has brackets.
    if orig_has_brackets:
        orig_brackets: list[str] = _extract_bracket_expressions(
            text=orig_caption,
        )
        para_brackets: list[str] = _extract_bracket_expressions(
            text=fixed,
        )
        if orig_brackets != para_brackets:
            logger.warning(
                (
                    "FLAG [Rule 3 - Bracket Mismatch] | image: %s "
                    "| row: %d | original: %s | paraphrase: %s"
                ),
                image_id,
                row_num,
                orig_brackets,
                para_brackets,
            )


def _write_csv(
    rows: list[dict[str, str]],
    output_path: str,
) -> None:
    """Write caption rows to a CSV file.

    Every field, including the header, is enclosed in double quotes
    (`csv.QUOTE_ALL`) to match the expected output format.

    Parameters
    ----------
    rows : list of dict of str to str
        Rows with `image` and `caption` keys, in output order.
    output_path : str
        Destination file path.

    Returns
    -------
    None
    """
    path: Path = Path(output_path)
    with path.open(
        mode="w",
        newline="",
        encoding="utf-8",
    ) as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["image", "caption"],
            quoting=csv.QUOTE_ALL,
        )
        writer.writeheader()
        writer.writerows(rowdicts=rows)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Main Workflow
# ----------------------------------------------------------------------

def main() -> None:
    """Run Stage 4 end to end.

    This function reads the original captions (`INPUT_ORIGINAL`) and the
    paraphrased captions (`INPUT_PARAPHRASE`), applies the full
    normalization pipeline to every paraphrase, runs all validation
    checks, and writes the fixed captions to `OUTPUT_FIXED`. Validation
    flags are written through the module logger to the console and to
    `LOG_FILE`. Rows are paired by position. If the two files differ in
    length, a warning is logged and only as many rows as the shorter
    file contains are processed and written.

    Raises
    ------
    FileNotFoundError
        If either input file does not exist.
    """
    logger.info("Loading original captions from: %s", INPUT_ORIGINAL)
    orig_rows: list[dict[str, str]] = _load_csv(filepath=INPUT_ORIGINAL)

    logger.info(
        "Loading paraphrased captions from: %s",
        INPUT_PARAPHRASE,
    )
    para_rows: list[dict[str, str]] = _load_csv(
        filepath=INPUT_PARAPHRASE,
    )

    if len(orig_rows) != len(para_rows):
        logger.warning(
            "Row count mismatch: original=%d, paraphrase=%d",
            len(orig_rows),
            len(para_rows),
        )

    fixed_rows: list[dict[str, str]] = []

    for idx, (orig_row, para_row) in enumerate(
        zip(orig_rows, para_rows)
    ):
        image_id: str = para_row.get("image", "")
        raw_para: str = para_row.get("caption", "")
        orig_caption: str = orig_row.get("caption", "")

        # Check whether the original caption has bracket expressions.
        orig_has_brackets: bool = bool(
            _extract_bracket_expressions(text=orig_caption),
        )

        # Apply the full normalization pipeline (bracket steps last).
        fixed: str = _fix_caption(
            raw=raw_para,
            orig_has_brackets=orig_has_brackets,
        )

        # Run all validation checks and log any flags.
        _validate_row(
            idx=idx,
            orig_row=orig_row,
            para_row=para_row,
            fixed=fixed,
            orig_has_brackets=orig_has_brackets,
        )

        fixed_rows.append(
            {
                "image": image_id,
                "caption": fixed,
            }
        )

    _write_csv(
        rows=fixed_rows,
        output_path=OUTPUT_FIXED,
    )
    logger.info("Fixed captions written to: %s", OUTPUT_FIXED)
    logger.info("Flagging log written to: %s", LOG_FILE)

# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
