"""Stage 1 of the Caption Augmentation Pipeline: LLM-Based Caption
Paraphrasing.

This module loads a corpus of human-annotated driving-scene captions,
generates a semantically equivalent paraphrase for every caption using
an instruction-tuned causal or vision-language model, and enforces a
multi-tier automatic quality gate (copy detection, bracketed
traffic-sign preservation, digit preservation, and dual-metric
semantic-similarity gating) before committing each paraphrase to disk.
The module is designed to run unmodified across heterogeneous
open-weight model families (Llama-3, Qwen3, Qwen3.5-MoE, Mistral-3.x,
Gemma-3, OLMo, and Falcon) and to be launched as a SLURM batch job on
Alliance clusters such as Nibi. The language model is placed with
`device_map="auto"`, while input tensors and the scoring models are
placed on the GPU selected by the `LOCAL_RANK` environment variable.

Outputs are two CSV files: the generated captions (`OUTPUT_CSV`) and
the per-caption similarity scores (`SIMILARITY_CSV`).
"""

from __future__ import annotations

import csv
import gc
import json as _json
import math
import os
import pandas as pd
import re
import torch

from difflib import get_close_matches
from pathlib import Path
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Mistral3ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Device and PyTorch Backend Configuration
# ----------------------------------------------------------------------

# `LOCAL_RANK` is exported by `torchrun` and similar launchers; it
# defaults to "0" for single-process runs. SLURM alone exports
# `SLURM_LOCALID`, not `LOCAL_RANK`, so `srun` launches without
# `torchrun` resolve to "cuda:0".
_local_rank: int = int(
    os.environ.get(
        key="LOCAL_RANK",
        default="0",
    )
)
device: torch.device = torch.device(f"cuda:{_local_rank}")

# cuDNN configuration: prioritize throughput over bit-for-bit
# determinism. This workload is inference-only and samples
# stochastically by default, so bit-for-bit reproducible kernels
# provide no benefit.
torch.backends.cudnn.deterministic = False  # If True, forces cuDNN to
                                            # use only deterministic
                                            # convolution algorithms.

torch.backends.cudnn.benchmark = True  # If True, cuDNN benchmarks
                                       # multiple convolution algorithms
                                       # and selects the fastest.

# Each `fp32_precision` setting accepts "ieee" or "tf32". "ieee" keeps
# full FP32 internal precision; "tf32" permits TensorFloat-32 internal
# computation, which is substantially faster on H100 GPUs but reduces
# the mantissa to 10 bits (about three significant decimal digits). The
# language model runs in bfloat16, so these settings mainly affect the
# float32 sentence-embedding models used for scoring.
torch.backends.fp32_precision = "tf32"
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"
torch.backends.cudnn.rnn.fp32_precision = "tf32"

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Path Configuration
# ----------------------------------------------------------------------

SCRIPT_DIR: Path = Path(__file__).resolve().parent

INPUT_CSV: Path = Path(
    os.getenv(
        key="INPUT_CSV",
        default=str(SCRIPT_DIR / "captions.csv"),
    )
).expanduser()

OUTPUT_CSV: Path = Path(
    os.getenv(
        key="OUTPUT_CSV",
        default=str(SCRIPT_DIR / "captions_generated.csv"),
    )
).expanduser()

SIMILARITY_CSV: Path = Path(
    os.getenv(
        key="SIMILARITY_CSV",
        default=str(SCRIPT_DIR / "captions_similarities.csv"),
    )
).expanduser()

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# LLM Identifier and Hugging Face Token
# ----------------------------------------------------------------------

MODEL_NAME: str = os.getenv(
    key="MODEL_NAME",
    default="meta-llama/Llama-3.1-8B-Instruct",
)
HF_TOKEN: str | None = os.getenv(key="HF_TOKEN")

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Hyperparameters and Quality-Gate Configuration
# ----------------------------------------------------------------------

PROMPT_VERSION: str = os.getenv(
    key="PROMPT_VERSION",
    default="v1",
)

BATCH_SIZE: int = int(
    os.getenv(
        key="BATCH_SIZE",
        default="32",
    )
)

MAX_INPUT_TOKENS: int = int(
    os.getenv(
        key="MAX_INPUT_TOKENS",
        default="1152",  # 18 * 64 = 1152.
    )
)

MAX_NEW_TOKENS: int = int(
    os.getenv(
        key="MAX_NEW_TOKENS",
        default="256",  # 4 * 64 = 256.
    )
)

DO_SAMPLE: bool = os.getenv(
    key="DO_SAMPLE",
    default="1",
) == "1"

TEMPERATURE: float = float(
    os.getenv(
        key="TEMPERATURE",
        default="0.75",
    )
)

TOP_P: float = float(
    os.getenv(
        key="TOP_P",
        default="0.90",
    )
)

REPETITION_PENALTY: float = float(
    os.getenv(
        key="REPETITION_PENALTY",
        default="1.05",
    )
)

NO_REPEAT_NGRAM_SIZE: int = int(
    os.getenv(
        key="NO_REPEAT_NGRAM_SIZE",
        default="4",
    )
)

RETRY_IF_COPY: int = int(
    os.getenv(
        key="RETRY_IF_COPY",
        default="4",
    )
)

METRIC_1_MODEL_NAME: str = os.getenv(
    key="METRIC_1_MODEL_NAME",
    default="sentence-transformers/paraphrase-mpnet-base-v2",
)

METRIC_1_FLOOR_MIN: float = float(
    os.getenv(
        key="METRIC_1_FLOOR_MIN",
        default="0.25",
    )
)

METRIC_1_FLOOR_MAX: float = float(
    os.getenv(
        key="METRIC_1_FLOOR_MAX",
        default="0.70",
    )
)

METRIC_2_MODEL_NAME: str = os.getenv(
    key="METRIC_2_MODEL_NAME",
    default="BAAI/bge-large-en-v1.5",
)

# Metric-2 floor defaults depend on the selected metric: ROUGE-L F1
# measures lexical overlap and therefore runs lower than embedding
# cosine similarity for valid paraphrases.
if METRIC_2_MODEL_NAME == "BAAI/bge-large-en-v1.5":
    temp_float_1: float = float(
        os.getenv(
            key="METRIC_2_FLOOR_MIN",
            default="0.25",
        )
    )
    temp_float_2: float = float(
        os.getenv(
            key="METRIC_2_FLOOR_MAX",
            default="0.70"
        )
    )
elif METRIC_2_MODEL_NAME == "ROUGE-L":
    temp_float_1: float = float(
        os.getenv(
            key="METRIC_2_FLOOR_MIN",
            default="0.10"
        )
    )
    temp_float_2: float = float(
        os.getenv(
            key="METRIC_2_FLOOR_MAX",
            default="0.30"
        )
    )
else:
    raise ValueError(
        "[ValueError] "
        "Unsupported `METRIC_2_MODEL_NAME`: "
        f"\"{METRIC_2_MODEL_NAME}\". Options:\n"
        f"    - sentence-transformers/paraphrase-mpnet-base-v2\n"
        f"    - BAAI/bge-large-en-v1.5\n"
        f"    - ROUGE-L\n"
    )

# Each constant is bound exactly once from the branch-specific temporary
# above, which avoids redefinition warnings from static analyzers when
# the default depends on a condition.
METRIC_2_FLOOR_MIN: float = temp_float_1
METRIC_2_FLOOR_MAX: float = temp_float_2

# Midpoint (in words) and steepness of the length-adaptive sigmoid
# floor; see `_sigmoid_floor`.
FLOOR_MIDPOINT: float = float(
    os.getenv(
        key="FLOOR_MIDPOINT",
        default="14.0",
    )
)
FLOOR_STEEPNESS: float = float(
    os.getenv(
        key="FLOOR_STEEPNESS",
        default="0.267",
    )
)

# Upper ceiling shared by both metrics. Scores are clamped to [0, 1],
# so the default of 1.0 effectively disables the near-copy ceiling.
METRIC_MAX: float = float(
    os.getenv(
        key="METRIC_MAX",
        default="1.0",
    )
)
RETRY_IF_LOW_METRIC: int = int(
    os.getenv(
        key="RETRY_IF_LOW_METRIC",
        default="4",
    )
)

# Prefix marking a prompt that carries pre-tokenized Mistral-3.x token
# IDs serialized as JSON (produced by `_apply_template`, consumed by
# `_generate_batch`). The NUL bytes make collisions with real prompt
# text practically impossible.
_MISTRAL_SENTINEL: str = "\x00MISTRAL_IDS\x00"

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Model-Family Detection Helpers
# ----------------------------------------------------------------------

def _is_mistral3_family(name: str) -> bool:
    """Detect whether a model identifier belongs to the Mistral-3
    family.

    Mistral-3 models (Mistral-Small-3.1 and 3.2) must be loaded with
    `Mistral3ForConditionalGeneration` instead of `AutoModelForCausalLM`
    because `Mistral3Config` is not registered in the AutoModel
    causal-LM mapping. Their tokenizer uses the `mistral-common` backend
    (`MistralCommonBackend`), whose `apply_chat_template` returns a
    token-ID list instead of a string; :func:`_apply_template` handles
    that path via `_MISTRAL_SENTINEL`.

    Parameters
    ----------
    name : str
        Hugging Face model identifier (e.g.,
        `"mistralai/Mistral-Small-3.1-24B-Instruct-2503"`).

    Returns
    -------
    bool
        True when the model requires `Mistral3ForConditionalGeneration`
        and the `_MISTRAL_SENTINEL`-prefixed pre-tokenization path;
        False otherwise.
    """
    n: str = name.lower()
    return "mistral-small-3." in n or "mistral3" in n


def _has_system_role(name: str) -> bool:
    """Detect whether a model's chat template accepts a system role.

    The chat templates of Gemma-3, OLMo, and Falcon do not accept a
    `"system"` role message and raise a `TemplateError` if one is
    passed. When this function returns False, :func:`_build_prompt` and
    :func:`_build_retry_prompt` fold the system prompt into the first
    user message instead of constructing a separate system turn.

    Parameters
    ----------
    name : str
        Hugging Face model identifier.

    Returns
    -------
    bool
        False for known system-role-unsupported model families (Gemma-3,
        OLMo, Falcon); True for all other models.
    """
    n: str = name.lower()
    no_system = ("gemma-3", "gemma3", "olmo", "falcon")
    if any(tag in n for tag in no_system):
        return False
    return True


def _is_large_llama3(name: str) -> bool:
    """Detect whether a model identifier is a large-scale Llama-3 model.

    Large Llama-3 models (70B, 72B, 90B, and 405B) tend to recite the
    system-prompt rules verbatim when sampling conditions are slightly
    off. Appending a one-word assistant prefill (`"it"`) anchors
    generation to a caption-like continuation and, in practice,
    suppresses rule recitation. This function identifies the models that
    need that prefill anchor, which :func:`_build_prompt` and
    :func:`_build_retry_prompt` then apply.

    Parameters
    ----------
    name : str
        Hugging Face model identifier.

    Returns
    -------
    bool
        True when the identifier contains `"llama-3"` or `"llama3"` and
        one of the size substrings `"70b"`, `"72b"`, `"90b"`, or
        `"405b"`; False otherwise.
    """
    n: str = name.lower()
    if not ("llama-3" in n or "llama3" in n):
        return False
    return any(tag in n for tag in ("70b", "72b", "90b", "405b"))


def _is_qwen3_family(name: str) -> bool:
    """Detect whether a model identifier belongs to the Qwen3 family.

    The match covers Qwen3, Qwen3.5, Qwen3.6, and any future Qwen3.x
    dense or mixture-of-experts (MoE) variant, because `"qwen3"` is a
    substring of all of their identifiers. :func:`_build_prompt` and
    :func:`_build_retry_prompt` use the result to pass
    `enable_thinking=False` to `apply_chat_template`, which suppresses
    chain-of-thought (CoT) generation in non-thinking inference mode.

    Parameters
    ----------
    name : str
        Hugging Face model identifier.

    Returns
    -------
    bool
        True when the model requires `enable_thinking=False` in
        `apply_chat_template`; False otherwise.

    Notes
    -----
    Qwen3.5-MoE models also match this predicate. Model-class routing
    in :func:`main` is independent of this function: it selects
    `Qwen3_5MoeForConditionalGeneration` through an explicit check for
    the substrings `"qwen3_5moe"` or `"qwen3.5-moe"`.
    """
    n: str = name.lower()
    return "qwen3" in n

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------

if PROMPT_VERSION == "v1":
    temp_str_1: str = (
        "Output in American English only. Do not use any other "
        "language.\n\n"
        
        
        "You paraphrase ONE driving traffic-scene caption written by a "
        "human annotator.\n\n"
        
        
        "Return exactly ONE sentence and nothing else.\n\n"

        
        "Hard meaning-preserving constraints:\n"
        
        "- RULE #1: Every bracketed expression in the original MUST "
        "appear in the output character-for-character with spaces "
        "inside brackets preserved. Never paraphrase, abbreviate, or "
        "drop them. "
        "WRONG: \"a right lane exit sign\" "
        "RIGHT: \"[ right lane must exit ] sign\".\n"
        
        "- RULE #2: Do NOT add square brackets to any term that is not "
        "already bracketed in the original caption. Brackets exist "
        "ONLY to mark traffic sign and road marking names. "
        "WRONG: \"a blue truck in the right [ lane ]\" "
        "RIGHT: \"a blue truck in the right lane\". "
        "WRONG: \"[ traffic light ] signal\" when original says "
        "\"traffic light\" without brackets. "
        "RIGHT: \"traffic light\".\n"
        
        "- RULE #3: Output ONLY the final paraphrased sentence; "
        "nothing else. Never write reasoning, alternatives, "
        "self-corrections, or commentary. Never use phrases such as: "
        "\"becomes\", \"is incorrect\", \"is not acceptable\", "
        "\"changed to\", \"as per rule\", \"the diversity rule\", "
        "\"preserving american\", \"space is removed\", or any other "
        "meta-language. If you are uncertain about a bracket name, "
        "copy it exactly as given and move on. Never write \"note\", "
        "\"here is\", \"below is\", \"the correct version\", "
        "\"corrected version\", or any self-referential commentary. "
        "Output ONLY the single paraphrased sentence and stop "
        "immediately.\n"
        
        "- RULE #4: Use American English spelling throughout. "
        "Examples: \"traveling\" not \"travelling\", \"color\" not "
        "\"colour\", \"center\" not \"centre\", \"license\" not "
        "\"licence\", \"sidewalk\" not \"pavement\", \"truck\" not "
        "\"lorry\", \"crosswalk\" not \"pedestrian crossing\", "
        "\"railroad crossing\" not \"railway crossing\", "
        "\"taillights\" not \"tail lights\". "
        "When in doubt, prefer the Merriam-Webster spelling.\n"
        
        "- RULE #5: Keep the same meaning and the same facts; do not "
        "add, remove, or change any entity, count, color, action, "
        "hazard, lane/road marking, sign/signal, road surface "
        "condition, weather, or lighting.\n"
        
        "- RULE #6: Only use information explicitly present in the "
        "original caption, sentence, or description; do not speculate "
        "about past/future or intent.\n"
        
        "- RULE #7: No proper names and no gender assumptions; "
        "use person, people, pedestrian, individual, adult, and "
        "child.\n"
        
        "- RULE #8: Write strictly from the ego-vehicle driver "
        "perspective, but do NOT use any first-person pronouns (I, me, "
        "my, mine, myself, we, our, ours, ourselves). Use "
        "\"the ego vehicle\" or \"the ego lane\" for self-references,"
        " and use spatial references (left, right, ahead, behind, "
        "near, far) for position. "
        "Examples: write \"in the ego lane\" not \"in my lane\"; "
        "write \"directly ahead\" not \"directly in front of me\"; "
        "write \"the left lane\" not \"the lane on my left\".\n"

        "- RULE #9: Preserve relative positions/distances (left, "
        "right, ahead, behind, near, and far) and any risk emphasis if "
        "present.\n"
        
        "- RULE #10: Use all lowercase letters throughout the output.\n"
        
        "- RULE #11: Represent ALL numbers as digits. "
        "The ONLY exception: the number 1 may also be written as "
        "\"one\", \"a\", or \"an\"; and hyphenated compound modifiers "
        "such as \"two-way\", \"two-lane\", or \"three-lane\" must "
        "stay as words. All other standalone numbers MUST be digits: "
        "never write \"two\", \"three\", \"four\", \"five\", \"six\", "
        "\"seven\", \"eight\", \"nine\", \"ten\". "
        "Correct: \"2 vehicles\", \"3 cars\", \"two-way street\", "
        "\"two-lane road\". "
        "Wrong: \"two vehicles\", \"three cars\", \"2-way street\", "
        "\"2-lane road\".\n"
        
        "- RULE #12: Avoid contractions. Do not use single or double "
        "quotes.\n\n"
        
        
        "Dataset formatting rules (match exactly):\n"
        
        "- Put one space before and after each comma.\n"
        
        "- End with a period with exactly one space before it.\n\n"
        
        
        "Diversity rule:\n"
        
        "- The paraphrase must not be identical to the original; "
        "change wording while preserving meaning.\n"
    )

    temp_str_2: str = (
        "Original caption:\n"
        
        "{caption}\n\n"
        
        
        "Output only the paraphrased caption: "
    )

else:
    temp_str_1: str = (
        "You are a paraphrasing assistant for driving-scene captions. "
        "Rewrite the given caption as a single sentence in American "
        "English. Follow every constraint below exactly.\n\n"
        
        
        "MEANING: Keep all facts identical - entities, counts, colors, "
        "actions, positions, weather, lighting, signs, and road "
        "markings. Do not add, remove, or change anything.\n\n"
        
        
        "BRACKETS: Every [ bracketed expression ] in the input must "
        "appear in the output character-for-character. Never "
        "paraphrase, drop, or add brackets. Brackets mark traffic sign "
        "and road marking names only.\n\n"
        
        
        "LANGUAGE: American English spelling (traveling, sidewalk, "
        "crosswalk, taillights, railroad crossing). All lowercase. No "
        "contractions. No quotes. No first-person pronouns; use "
        "\"the ego vehicle\" or \"the ego lane\" for "
        "self-reference.\n\n"
        
        
        "NUMBERS: Write all numbers as digits except: \"1\" may be "
        "\"a\", \"an\", or \"one\"; hyphenated modifiers (two-way, "
        "two-lane, three-lane) stay as words.\n\n"
        
        
        "POSITIONS: Preserve all spatial references (left, right, "
        "ahead, behind, near, far) exactly.\n\n"
        
        
        "FORMAT: One sentence ending with \" .\" (space then period). "
        "One space before and after each comma. "
        "Output the sentence and nothing else.\n"
    )

    temp_str_2: str = (
        "Caption: {caption}\n\n"
        
        
        "Paraphrase (one sentence, same meaning, different wording): "
    )

SYSTEM_PROMPT: str = temp_str_1
USER_PROMPT: str = temp_str_2

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Lookup Tables and Regex Patterns
# ----------------------------------------------------------------------

# Used for detecting meta-language or self-correction leakage in the
# model's output.
_SELF_CORRECT_RE: re.Pattern = re.compile(
    pattern=(
        r"becomes\b|this is incorrect|is not acceptable\b"
        r"|is not correct\b|changed to\b|is changed to\b|as per rule\b"
        r"|per rule\b|the diversity rule\b|the paraphrase\b"
        r"|lower case\b|so use\b|is in lower case\b"
        r"|preserving american\b|preserving the\b|is removed before\b"
        r"|space is removed\b|is not allowed\b"
        r"|however ,\s*merge is not\b|traffic merge left is\b"
        r"|thru traffic is\b|include these exact word\b"
        r"|match (?:the )?diversity rule\b|match these bracket\b"
        r"|must contain these exact\b|donot abbreviate\b"
        r"|do not abbreviate\b|that can\s*be written as a word\b"
        r"|critical[:\s]+(?:your|each|all|every)\b"
        r"|output must contain\b|your output must\b"
        r"|never write\b|do not recite\b|donot recite\b"
        r"|rule\s*#?\s*\d\b|correct\s+\d+\s+\w+\.\s+incorrect"
    ),
    flags=re.IGNORECASE,
)

# Used for creating domain word lists to be used by `_fix_merged_words`.
_FUNC_WORDS: str = r"(?:a|an|the|of|in|on|at|and|or|with|its|to|by)"
_CONT_WORDS: str = (
    r"(?:right|left|lane|vehicle|truck|van|bus|car|street|light|sign|"
    r"ego|white|black|blue|red|green|yellow|ahead|behind|near|far|"
    r"broken|solid|dashed|road|highway|crosswalk|sidewalk|there|are|is|"
    r"nearby|distance|forward|oncoming|parked|turning|merging)"
)
_MERGE_PATTERN_FC: re.Pattern = re.compile(
    pattern=rf"(?<!\w)({_FUNC_WORDS})({_CONT_WORDS})(?!\w)",
    flags=re.IGNORECASE,
)
_MERGE_PATTERN_CF: re.Pattern = re.compile(
    pattern=rf"(?<!\w)({_CONT_WORDS})({_FUNC_WORDS})(?!\w)",
    flags=re.IGNORECASE,
)
_MERGE_PATTERN_CC: re.Pattern = re.compile(
    pattern=rf"(?<!\w)({_CONT_WORDS})({_CONT_WORDS})(?!\w)",
    flags=re.IGNORECASE,
)

# Used for correcting character-level artifacts for common traffic
# terminology variants.
_DOMAIN_TYPOS: List[Tuple[re.Pattern, str]] = [
    
    # Taillights
    (re.compile(r"\bta[io]l+i?g?hts?\b", flags=re.IGNORECASE), "taillights"),
    (re.compile(r"\bta\s+il+ights?\b", flags=re.IGNORECASE), "taillights"),
    (re.compile(r"\btail+ights?\b", flags=re.IGNORECASE), "taillights"),
    
    # Headlights
    (re.compile(r"\bhead\s*li+ghts?\b", flags=re.IGNORECASE), "headlights"),
    
    # Crosswalk
    (re.compile(r"\bcrosswall\b", flags=re.IGNORECASE), "crosswalk"),
    (re.compile(r"\bcrosswalks?\s+s\b", flags=re.IGNORECASE), "crosswalks"),
    (re.compile(r"\bcrosswalk\s+s\b", flags=re.IGNORECASE), "crosswalks"),
    
    # Sidewalk
    (re.compile(r"\bsidewalk\s+s\b", flags=re.IGNORECASE), "sidewalks"),
    
    # Lane(s)
    (re.compile(r"\blane\s+s\b", flags=re.IGNORECASE), "lanes"),
    (re.compile(r"\blaness?\b", flags=re.IGNORECASE), "lanes"),

    # Taxicab / Taxi
    (re.compile(r"\btaxi\s*cabb?s?\b", flags=re.IGNORECASE), "taxicabs"),
    (re.compile(r"\btaxiess?\b", flags=re.IGNORECASE), "taxis"),

    # Vehicle(s) Merge Artifacts
    (re.compile(r"\bvehicless?\b", flags=re.IGNORECASE), "vehicles"),

    # Guardrail
    (re.compile(r"\bguard\s+rail\b", flags=re.IGNORECASE), "guardrail"),
    (re.compile(r"\bguard\s+rails\b", flags=re.IGNORECASE), "guardrails"),
]

# Used for detecting spurious BPE gaps in the output.
_BPE_REPAIR_RE: re.Pattern = re.compile(
    r"\b([a-z]{2,})"  # Leading fragment: at least 2 alpha chars.
    r" "  # Exactly one space (the spurious BPE gap).
    r"([a-z]{1,3})"  # Trailing fragment (1--3 alpha characters).
    r"\b(?=[^a-z]|$)"  # Trailing fragment must end at a word boundary.
)

# Used for detecting inline Chain-of-Thought (CoT) leakage from Qwen3
# non-thinking mode.
_COT_LEAKAGE_RE: re.Pattern = re.compile(
    pattern=(
        r"\s*\b(?:note\s*:|here\s+is|below\s+is"
        r"|corrected\s+version|the\s+correct(?:\s+final)?"
        r"|the\s+final\s+answer|it\s+seems"
        r"|there\s+was\s+an\s+(?:error|attempt)"
        r"|as\s+per\s+(?:the\s+)?rules?"
        r"|the\s+above\s+(?:response|output|version)"
        r"|preserve\s+relative\s+(?:positions?|distances?|spatial)"
        r"|use\s+american\s+english"
        r"|avoid\s+contract"
        r"|keep\s+the\s+same\s+meaning"
        r"|represent\s+all\s+numbers"
        r"|write\s+strictly\s+from"
        r"|output\s+only\s+the\s+(?:single|final|correct|paraph)"
        r"|do\s*not\s+use\s+(?:any|single|double|first)"
        r"|never\s+(?:write|use|add|start)"
        r"|versions?\.\s*rule"
        r"|donot\s*use|donotuse)\b"
        r"[^.]*\."
    ),
    flags=re.IGNORECASE,
)

# Used for preserving canonical hyphenated compound expressions present
# in the dataset by collapsing spaced or missing hyphens to be used by
# `_normalize_caption`.
_HYPHENATED_COMPOUNDS: List[str] = [
    "one-way", "two-way", "multi-lane", "low-speed", "single-lane",
    "one-car", "y-junction", "left-pointing", "right-pointing",
    "left-turn", "right-turn", "left-hand", "right-side", "right-hand",
    "straight-through", "u-turn", "two-lane", "striped-red-and-white",
    "wrong-way", "on-ramp", "chain-link",
]
_HYPHEN_PATTERNS: List[Tuple[re.Pattern, str]] = []
for _compound in _HYPHENATED_COMPOUNDS:
    _parts = _compound.split("-")
    _sep = r"\s*[-\u2013]?\s*"  # Optional space-hyphen-space.
    _pat = r"\b" + _sep.join(re.escape(p) for p in _parts) + r"\b"
    _HYPHEN_PATTERNS.append(
        (
            re.compile(
                pattern=_pat,
                flags=re.IGNORECASE
            ),
            _compound,
        )
    )

# Used for mapping number words to digit strings to be used by
# `_normalize_caption`.
_NUM_WORDS: Dict[str, str] = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

# Used for detecting bracketed expressions that appear to be
# meta language.
_BRACKET_WITH_SUFFIX_RE: re.Pattern = re.compile(
    pattern=r"\[[^\[\]\n]*\]\s*(?:signs?|markings?)",
    flags=re.IGNORECASE,
)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Helper Functions
# ----------------------------------------------------------------------

def _truncate_at_self_correction(s: str) -> str:
    """Remove everything from the first self-correction phrase onward.

    Some models append meta-commentary (e.g., "becomes", "changed to",
    "as per rule #3") immediately after the caption they generate.
    `_SELF_CORRECT_RE` matches these phrases; everything from the match
    start to the end of the string is discarded.

    The truncated prefix is returned only when it contains at least 4
    words, avoiding near-empty outputs (which score approximately 0
    cosine similarity and correctly trigger the retry logic in
    :func:`main`). When the truncated prefix is too short, the original
    string is returned unchanged so that the caller receives a signal to
    retry rather than committing a near-empty caption.

    Parameters
    ----------
    s : str
        Model output string, already lowercased and whitespace-collapsed
        by earlier steps of :func:`_normalize_caption`.

    Returns
    -------
    str
        Truncated string ending just before the first self-correction
        phrase, or the original string if no match is found or if the
        truncated result contains fewer than 4 words.
    """
    m: re.Match | None = _SELF_CORRECT_RE.search(s)
    if not m:
        return s
    truncated: str = s[: m.start()].strip()
    
    # Require at least 4 words in the truncated prefix to avoid keeping
    # near-empty fragments; fall back to the full string to trigger
    # retry.
    return truncated if len(truncated.split()) >= 4 else s


def _fix_merged_words(s: str) -> str:
    """Insert spaces between common merged word pairs.

    BPE tokenization can produce outputs where adjacent words are run
    together (e.g., `"ofthestreet"`, `"inlane"`, `"vehicleahead"`).
    Three compiled patterns handle the three structural cases:

    - `_MERGE_PATTERN_FC`: function-word immediately followed by a
      content-word (e.g., `"oflane"` -> `"of lane"`).
    - `_MERGE_PATTERN_CF`: content-word immediately followed by a
      function-word (e.g., `"lanethe"` -> `"lane the"`).
    - `_MERGE_PATTERN_CC`: two content-words merged (e.g.,
    `"vehiclelane"` -> `"vehicle lane"`).

    All three patterns are applied iteratively (up to 10 passes), until
    the string stabilizes, to handle triple-merges such as
    `"ofthestreet"` -> `"of the street"`.

    Parameters
    ----------
    s : str
        Input string potentially containing merged token pairs.

    Returns
    -------
    str
        String with spaces inserted between all recognized merged pairs.
    """
    prev: str | None = None
    _iters: int = 0
    
    # Bounded to 10 passes: empirically sufficient for the observed
    # merge depth while guaranteeing termination on adversarial input.
    while prev != s and _iters < 10:
        prev = s
        s = _MERGE_PATTERN_FC.sub(r"\1 \2", s)
        s = _MERGE_PATTERN_CF.sub(r"\1 \2", s)
        s = _MERGE_PATTERN_CC.sub(r"\1 \2", s)
        _iters += 1
    return s


def _fix_domain_typos(s: str) -> str:
    """Apply compiled regex substitutions to fix common traffic-term
    typos.

    This function corrects character-level artifacts that arise from
    tokenizer rounding or BPE re-composition for high-frequency domain
    words:`taillights`, `headlights`, `crosswalk(s)`, `sidewalk(s)`,
    `lane(s)`, `taxicab(s)`, `vehicle(s)`, and `guardrail(s)`. All
    patterns are case-insensitive and pre-compiled in `_DOMAIN_TYPOS` at
    import time.

    Parameters
    ----------
    s : str
        Input string potentially containing misspelled traffic terms.

    Returns
    -------
    str
        String with all matched domain-specific typos replaced by their
        canonical forms.
    """
    for pattern, replacement in _DOMAIN_TYPOS:
        s = pattern.sub(replacement, s)
    return s


def _apply_template(
    tokenizer: AutoTokenizer,
    messages: List[Dict],
    model_name: str,
    extra_kwargs: Optional[Dict] = None,
) -> str:
    """Apply the tokenizer's chat template with cross-model
    compatibility.

    This function centralizes all `apply_chat_template` calls so that
    model-specific quirks are handled in a single place and do not leak
    into callers. Three families require special treatment:

    1. **Mistral-3.x**: `MistralCommonTokenizer.apply_chat_template`
       returns a token-ID list (or a `BatchEncoding` with `.input_ids`),
       not a decodable string. This function serializes those IDs as a
       JSON payload prefixed by `_MISTRAL_SENTINEL` so that
       :func:`_generate_batch` can detect and bypass the string-encoding
       step. Any trailing short assistant-prefill message is stripped
       first, because `MistralCommonTokenizer` raises on non-tool-call
       assistant turns.
    2. **Qwen3 Family**: `enable_thinking=False` must be forwarded to
       suppress CoT token generation (passed via *extra_kwargs*).
    3. **Older Tokenizers**: Some tokenizers reject unrecognized keyword
       arguments. A `TypeError` fallback retries without extra kwargs so
       that generation does not abort.

    Parameters
    ----------
    tokenizer : AutoTokenizer
        Hugging Face tokenizer instance with `apply_chat_template`
        support.
    messages : list of dict
        List of role/content message dicts in OpenAI format (e.g.,
        `[{"role": "system", "content": "..."}]`).
    model_name : str
        Hugging Face model identifier used for Mistral-3 family
        detection. Required because `AutoTokenizer` with `use_fast=True`
        may resolve to a `PreTrainedTokenizerFast` whose class name does
        not contain `"mistral"`, making class-name dispatch unreliable.
    extra_kwargs : dict, optional
        Additional keyword arguments forwarded verbatim to
        `apply_chat_template` (e.g., `{"enable_thinking": False}` for
        Qwen3). Defaults to `{}` when `None`.

    Returns
    -------
    str
        Formatted prompt string ready for tokenization, or a
        `_MISTRAL_SENTINEL`-prefixed JSON string encoding a flat list of
        token IDs for Mistral-3.x models (consumed by
        :func:`_generate_batch`).
    """
    if extra_kwargs is None:
        extra_kwargs = {}

    # Dispatch to the Mistral pre-tokenization path when either:
    # (a) the model name is explicitly a Mistral-3.x variant, or
    # (b) the tokenizer class name contains "mistral" (fallback guard
    #     for edge cases where the model name alone is ambiguous).
    _use_mistral_path: bool = (
        _is_mistral3_family(model_name)
        or "mistral" in type(tokenizer).__name__.lower()
    )

    if _use_mistral_path:
        
        # `MistralCommonTokenizer.apply_chat_template` returns a
        # token-ID list, not a decodable string. Strip any trailing
        # short assistant-prefill message (<= 3 words) because
        # `MistralCommonTokenizer` raises on assistant turns that are
        # not tool-call completions.
        _mistral_messages: List[Dict] = [
            m for m in messages
            if not (
                m.get("role") == "assistant"
                and m == messages[-1]
                and len(m.get("content", "").split()) <= 3
            )
        ]
        _encoded = tokenizer.apply_chat_template(
            _mistral_messages,
            return_tensors=None,  # Plain Python list.
            add_generation_prompt=True,
        )

        # Normalize: `MistralCommonTokenizer` may return a
        # `BatchEncoding` (with `.input_ids`) or a bare list depending
        # on the version.
        if hasattr(_encoded, "input_ids"):
            _raw_ids = _encoded.input_ids
            _token_ids: List[int] = (
                list(_raw_ids[0])
                if (
                    isinstance(_raw_ids, (list, tuple))
                    and _raw_ids
                    and isinstance(_raw_ids[0], (list, tuple))
                )
                else list(_raw_ids)
            )
        else:
            _token_ids = list(_encoded)

        return _MISTRAL_SENTINEL + _json.dumps(_token_ids)

    _has_prefill: bool = (
        bool(messages) and messages[-1].get("role") == "assistant"
    )
    
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not _has_prefill,
            **extra_kwargs,
        )
    except (TypeError, Exception) as e:
        # Some tokenizers reject unknown `kwargs` (e.g., older versions
        # that do not yet support `enable_thinking`); fall back without
        # them.
        print(
            f"[WARNING] `apply_chat_template` fallback triggered: "
            f"{type(e).__name__}: {e}\n"
        )
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=not _has_prefill,
        )


def _normalize_caption(text: str) -> str:
    """Normalize a raw model output into the canonical caption format.

    This is the central post-processing pipeline applied to every
    decoded model string before it is scored or written to disk. Steps
    are applied in the following order:

    1.  Strip Mistral `MistralCommonBackend` decoded-template artifacts
        (`s>` prefix and malformed system-prompt leakage).
    2.  Strip DeepSeek-R1 / QwQ `<think>...</think>` blocks.
    3.  Strip Qwen3 alternate thinking delimiters
        `<|think|>...<|/think|>`.
    4.  Strip Llama-4 `<|eot|>` end-of-turn artifact.
    5.  Strip Mistral-3.2 meta-instruction prefix leakage (e.g., outputs
        that begin with "include these exact word..." or
        "critical: your...").
    6.  Strip Mistral-3.x decoded instruction-template artifacts
        (`/inst`, `/synthsimilarity prompt`, `+++` readme blocks).
    7.  Detect and clear Llama-3.3-70B rule-recitation leakage; when
        the output starts with a numbered rule header, the entire
        text is cleared so the near-empty result scores approximately 0
        and triggers retry.
    8.  Truncate at the Phi-4 code-corpus separator `<|`.
    9.  Collapse whitespace and lowercase the string.
    10. Repair BPE intra-word spaces (e.g., `"lan e"` -> `"lane"`)
        iteratively until stable; skips standalone `"a"` / `"i"` to
        avoid absorbing real words.
    11. Strip inline COT leakage; sentences starting with
        self-referential phrases such as `"note:"`, `"here is"`,
        `"below is"`, etc.
    12. Keep only the first output sentence by finding the first
        canonical terminal `" ."` that is not a decimal artifact.
    13. Truncate at self-correction phrases (secondary guard via
        :func:`_truncate_at_self_correction`).
    14. Strip CJK characters (Chinese/Japanese/Korean, a Qwen artifact).
    15. Re-collapse whitespace, then remove non-ASCII characters.
    16. Remove all quote characters (plain `'` / `"` and curly Unicode
        variants).
    17. Replace underscores with spaces (tokenizer artifact).
    18. Remove bracket expressions containing meta language (Llama-70B
        reasoning leakage such as `[incorrect]`, `[changed to]`).
    19. Normalize bracket delimiters: `(`, `{` -> `[` and
        `)`, `}` -> `]`.
    20. Ensure exactly one space inside every bracket token.
    21. Standardize comma spacing to one space on each side; collapse
        consecutive double-comma artifacts.
    22. Strip illegal punctuation: `{`, `}`, `(`, `)`, `:`, `;`, `?`,
        `!`, and ellipsis forms (`...` / the Unicode ellipsis
        character).
    23. Re-collapse whitespace, then repair merged word pairs via
        :func:`_fix_merged_words`.
    24. Fix domain-specific typos via :func:`_fix_domain_typos`.
    25. Normalize hyphenated compound expressions (e.g., `"two lane"`
        -> `"two-lane"`) using `_HYPHEN_PATTERNS`.
    26. Convert number words to digits (e.g., `"three"` -> `"3"`) via
        `_NUM_WORDS`; hyphenated compounds are skipped.
    27. Ensure a terminal `" ."` (exactly one space then a period).

    Parameters
    ----------
    text : str
        Raw decoded string from the language model.

    Returns
    -------
    str
        Normalized caption string in the canonical dataset format.
    """
    
    # 1. Strip Mistral `MistralCommonBackend` decoded-template
    # artifacts.
    text = re.sub(
        pattern=r"^\s*s>\s*",
        repl="",
        string=text,
    )
    text = re.sub(
        pattern=r"^\s*[\]\[/\\]+\s*(?:stemp|instm*instm*|inistsystem"
        r"|sysetem|system\s*pr[o0]m?p?t?|output\s+only\s+the\s+system"
        r"|s(?:ystem)?\s*pro?mp?t?)\b[^.]*?(?=\s+(?:it\s+is|there\s+is"
        r"|a\s+|the\s+|[a-z]))",
        repl="",
        string=text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    
    # 2. Strip DeepSeek-R1 / QwQ / any thinking-model
    # `<think>...</think>` blocks.
    text = re.sub(
        pattern=r"<think>.*?</think>",
        repl="",
        string=text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # 3. Strip Qwen3 alternate thinking delimiters
    # `<|think|>...<|/think|>`.
    text = re.sub(
        pattern=r"<\|think\|>.*?<\|/think\|>",
        repl="",
        string=text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # 4. Strip Llama-4 <|eot|> end-of-turn artefact.
    text = re.sub(
        pattern=r"<\|eot\|>.*",
        repl="",
        string=text,
        flags=re.DOTALL,
    )
    
    # 5. Strip Mistral-3.2 meta-instruction prefix leakage.
    _meta_prefix_match: re.Match | None = re.search(
        pattern=r"(?:"
        r"include\s+these\s+exact\s+word"
        r"|match\s+(?:the\s+)?diversity\s+rule"
        r"|original\s+that\s+were\s+words\s+such\s+as"
        r"|match\s+these\s+bracket"
        r"|critical\s+(?:your|each|all|every|the)"
        r"|donot\s+abbreviate"
        r"|must\s+contain\s+these\s+exact"
        r"|correct\s+\d+\s+\w+\.\s+incorrect"
        r"|that\s+can\s*be\s+written\s+as\s+a\s+word\s+is"
        r"|thatcanbe\s+written"
        r")",
        string=text,
        flags=re.IGNORECASE,
    )
    if _meta_prefix_match:
        _after_meta: str = text[_meta_prefix_match.start():]
        _last_dot: int = _after_meta.rfind(".")
        if _last_dot > 0:
            _candidate: str = _after_meta[_last_dot + 1:].strip()
            text = _candidate if len(_candidate.split()) >= 4 else ""
        else:
            text = ""
    
    # 6. Strip Mistral-3.x decoded instruction-template artifacts.
    text = re.sub(
        pattern=r"/(?:inst|synthsimilarity\s+prompt"
        r"|symilaritydifference\s+prompt|differencesdistance\s+prompt"
        r"|systm|insyst|inss|syst\w*)\b[^.]*",
        repl="",
        string=text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        pattern=r"\+{3,}.*",
        repl="",
        string=text,
        flags=re.DOTALL,
    )  # Strip +++ readme / dataset blocks

    # 7. Detect Llama-3.3-70B rule-recitation leakage. The 70B model
    # occasionally generates the system-prompt rules verbatim instead of
    # a caption. When the output starts with an instruction phrase
    # rather than a driving-scene description, clear the entire text so
    # that `_normalize_caption` returns a near-empty " ." which scores
    # approximately 0 cosine similarity and triggers the retry logic in
    # `main()`.
    if re.match(
        pattern=r"^\s*[\-\*\d\.]+\s*(?:"
        r"meaning[:\s]|brackets[:\s]|language[:\s]|numbers[:\s]"
        r"|positions[:\s]|format[:\s]"
        r"|keep\s+all\s+facts|every\s+\[?\s*bracketed"
        r"|american\s+english\s+spelling"
        r"|write\s+all\s+numbers\s+as\s+digits"
        r"|preserve\s+all\s+spatial"
        r"|one\s+sentence\s+ending\s+with"
        r"|output\s+the\s+sentence\s+and\s+nothing"
        r"|rule\s*#?\s*\d|never\s+write|do\s+not\s+use"
        r"|output\s+only\s+the\s+(?:single|final|correct)"
        r"|preserve\s+relative|use\s+american"
        r"|avoid\s+contract|keep\s+the\s+same\s+meaning"
        r"|represent\s+all\s+numbers|write\s+strictly\s+from"
        r"|donot\s+use|donotuse"
        r")",
        string=text.strip(),
        flags=re.IGNORECASE,
    ):
        text = ""

    # 8. Truncate at Phi-4 code-corpus separator.
    phi_cut: re.Match | None = re.search(
        pattern=r"<\|",
        string=text,
    )
    if phi_cut:
        text = text[: phi_cut.start()]

    # 9. Collapse whitespace and lowercase. `s` is the working variable
    # for the remainder of the pipeline.
    s: str = " ".join(text.strip().split()).lower()

    # 10. Repair BPE intra-word spaces produced by tiktoken-based
    # decoders (Qwen3, GPT-style). These manifest as a single space
    # inserted inside a word (e.g., "lan e" -> "lane",
    # "nearb y" -> "nearby", "silv r" -> "silver"). Iterate until stable
    # to handle consecutive split tokens.
    _prev: str | None = None
    while _prev != s:
        _prev = s
        s = _BPE_REPAIR_RE.sub(
            lambda m: (
                m.group(1) + m.group(2)  # Merge: "lan" + "e" -> "lane".
                if (m.group(1) + m.group(2)).isalpha()  # Only merge
                                                        # all-alpha
                                                        # tokens.
                and m.group(2) not in {"a", "i"}  # Never eat standalone
                                                  # "a"/"i".
                else m.group(0)  # Leave unchanged if guard fails.
            ),
            s,
        )

    # 11. Strip inline CoT leakage (Qwen3 non-thinking mode soft
    # reasoning). It removes sentences that begin with self-referential
    # phrases such as "note:", "here is the corrected version", "below
    # is", etc.
    s = _COT_LEAKAGE_RE.sub(
        repl="",
        string=s,
    )

    # 12. Keep only the first output sentence, discarding any trailing
    # self-corrections or commentary that survived step 7. Find the
    # first " ." that is NOT a decimal artifact (i.e., not preceded by
    # a digit and not followed by a digit).
    _fp_match: re.Match | None = re.search(
        pattern=r"(?<!\d) \.(?!\d)",
        string=s,
    )
    if _fp_match:
        s = s[: _fp_match.end()].strip()

    # 13. Truncate at self-correction phrases (secondary guard).
    s = _truncate_at_self_correction(s=s)

    # 14. Strip CJK characters (Chinese/Japanese/Korean, a Qwen
    # artifact).
    s = re.sub(
        pattern=r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]",
        repl="",
        string=s,
    )

    # 15. Re-collapse after CJK removal, then strip non-ASCII
    # characters.
    s = " ".join(s.split())
    s = re.sub(
        pattern=r"[^\x00-\x7F]+",
        repl=" ",
        string=s,
    )

    # 16. Remove all quote variants (plain and curly Unicode).
    s = s.replace('"', "").replace("\u201c", "").replace("\u201d", "")
    s = s.replace("'", "").replace("\u2018", "").replace("\u2019", "")

    # 17. Replace tokenizer artifact: underscore -> space.
    s = s.replace("_", " ")

    # 18. Remove brackets containing meta language (Llama-70B reasoning
    # leakage).
    s = re.sub(
        pattern=r"\[[^\]]*(?:incorrect|so:|use:|should be|wrong|"
        r"mistake|not correct|not acceptable|instead|"
        r"changed to|merger|keeps right|keep left|"
        r"keep to the|keep going|keep straight|"
        r"keep right sign)[^\]]*\]",
        repl="",
        string=s,
        flags=re.IGNORECASE,
    )

    # 19. Normalize bracket delimiters: ( { --> [ and ) } --> ]. It
    # allows optional whitespace before the closing delimiter so that
    # "stop ) sign" and "straight only )" are caught correctly.
    s = re.sub(
        pattern=r"[\[({]\s*([^\[\](){}\n]*?)\s*[\)}\]]",
        repl=r"[\1]",
        string=s,
    )

    # 20. Ensure exactly one space inside bracket tokens.
    s = re.sub(
        pattern=r"\[\s*",
        repl="[ ",
        string=s,
    )
    s = re.sub(
        pattern=r"\s*\]",
        repl=" ]",
        string=s,
    )
    s = re.sub(
        pattern=r"\](?=\w)",
        repl="] ",
        string=s,
    )
    s = re.sub(
        pattern=r"(?<=\w)\[",
        repl=" [",
        string=s,
    )

    # 21. Standardize comma spacing: one space on each side.
    s = re.sub(
        pattern=r"\s*,\s*",
        repl=" , ",
        string=s,
    )
    s = re.sub(
        pattern=r"( , )+",
        repl=" , ",
        string=s,
    )  # Collapse accidental double commas.

    # 22. Strip illegal punctuation characters.
    # Allowed: commas, periods, hyphens (inside hyphenated words),
    # [, and ]. Removed: { } ( ) : ; ? ! and all ellipsis forms (both
    # "..." and the Unicode ellipsis character). Order matters: ellipsis
    # must be removed before the remaining bare punctuation stripped
    # below.
    s = re.sub(
        pattern=r"\.{2,}", 
        repl=" ", 
        string=s,
    )  # "..." and ".." -> space
    s = re.sub(
        pattern=r"[{}():;?!]", 
        repl=" ", 
        string=s,
    )  # Strip all illegal punctuation characters.
    
    # 23. Re-collapse whitespace, then repair merged words.
    s = " ".join(s.split())
    s = _fix_merged_words(s)
    s = " ".join(s.split())

    # 24. Fix domain-specific typos.
    s = _fix_domain_typos(s)

    # 25. Normalize hyphenated compound expressions.
    for pat, canonical in _HYPHEN_PATTERNS:
        s = pat.sub(
            repl=canonical,
            string=s,
        )

    # 26. Convert number words to digits; skip hyphenated compounds
    # (e.g., "two-lane" must remain a word per the prompt rules).
    for word, digit in _NUM_WORDS.items():
        s = re.sub(
            pattern=rf"\b{word}\b(?!-)",
            repl=digit,
            string=s,
        )

    # 27. Ensure terminal " ." (space + period).
    if s.endswith(".") and not s.endswith(" ."):
        s = s[:-1].rstrip() + " ."
    elif not s.endswith(" ."):
        s = s.rstrip() + " ."

    return s


def _sigmoid_floor(
    n: int,
    floor_min: float,
    floor_max: float,
) -> float:
    """Compute a sigmoid-scaled quality floor for a caption of length
    *n*.

    Short captions are inherently easier to paraphrase with
    surface-level word substitution, so they receive a higher relative
    floor to prevent trivially similar paraphrases from passing the
    gate. Long, information-dense captions allow more paraphrase
    diversity, so their floor is lower. This is modeled as a sigmoid
    that rises smoothly from *floor_min* at very short lengths to
    *floor_max* at very long lengths.

    The inflection point and rise rate are controlled by the
    module-level constants `FLOOR_MIDPOINT` and `FLOOR_STEEPNESS`. The
    exponent argument is clamped to [-88, 88] to prevent `float`
    overflow on extreme caption lengths or unusually large steepness
    values.

    Parameters
    ----------
    n : int
        Word count of the caption (including the terminal period token).
    floor_min : float
        Lower asymptote (floor value as *n* approaches 0).
    floor_max : float
        Upper asymptote (floor value as *n* approaches infinity).

    Returns
    -------
    float
        Scaled floor value in the closed interval
        `[floor_min, floor_max]`.
    """
    
    # Clamp the exponent to [-88, 88] to avoid float overflow on extreme
    # caption lengths or unusually large `FLOOR_STEEPNESS` values
    # (exp(88) is close to the `float64` overflow boundary).
    _exp_arg: float = max(
        -88.0,
        min(
            88.0,
            -FLOOR_STEEPNESS * (n - FLOOR_MIDPOINT),
        ),
    )
    sig: float = 1.0 / (1.0 + math.exp(_exp_arg))
    return floor_min + (floor_max - floor_min) * sig


def _resolve_local_model_path(
    model_name: str,
    hf_hub_cache: str,
) -> str:
    """Resolve a Hugging Face model identifier to its local snapshot
    path.

    Hugging Face Hub caches downloaded models under a deterministic
    directory structure:
    `{hf_hub_cache}/models--{org}--{model}/snapshots/{hash}/`. When
    multiple snapshots exist (e.g., after updates), this function
    selects the most recently modified one to ensure the freshest
    weights are used.

    If no local snapshot is found, because the model has never been
    downloaded or the cache path is wrong, *model_name* is returned
    unchanged, allowing `from_pretrained` to fall back to a Hub
    download.

    Parameters
    ----------
    model_name : str
        Hugging Face repository identifier in `"org/model"` format (e.g.,
        `"meta-llama/Llama-3.1-8B-Instruct"`).
    hf_hub_cache : str
        Absolute path to the Hugging Face hub cache directory (typically
        `~/.cache/huggingface/hub`).

    Returns
    -------
    str
        Absolute path string to the most-recently-modified snapshot
        directory under the cache, or *model_name* unchanged when no
        local snapshot is found.
    """
    cache_dir: str = os.path.join(
        hf_hub_cache,
        "models--" + model_name.replace("/", "--"),
        "snapshots",
    )
    if not os.path.isdir(cache_dir):
        return model_name
    snapshots: List[str] = [
        os.path.join(cache_dir, d)
        for d in os.listdir(cache_dir)
        if os.path.isdir(os.path.join(cache_dir, d))
    ]
    if not snapshots:
        return model_name
    return max(snapshots, key=os.path.getmtime)


def _build_bracket_vocabulary(captions: List[str]) -> set:
    """Scan all captions and collect every unique normalized bracket
    span.

    Traffic-sign and road-marking names are annotated in the dataset
    with a canonical bracket-plus-suffix format, (e.g., `[ stop ] sign`
    or `[ right lane must exit ] sign`. This function extracts all such
    spans from the full corpus of original captions and returns a set
    that is used by :func:`_correct_output_brackets` to validate and
    repair model outputs.

    Called once in :func:`main` after captions have been lowercased so
    that the vocabulary is in the same case as every output that passes
    through :func:`_normalize_caption`.

    Parameters
    ----------
    captions : list of str
        List of lowercased original caption strings.

    Returns
    -------
    set of str
        Set of unique normalized bracket+suffix spans (e.g.,
        `{"[ stop ] sign", "[ right lane must exit ] sign", ...}`).
    """
    vocab: set = set()
    for caption in captions:
        for m in _BRACKET_WITH_SUFFIX_RE.finditer(caption):
            span: str = m.group(0)
            span = re.sub(
                pattern=r"\[\s*",
                repl="[ ",
                string=span,
            )
            span = re.sub(
                pattern=r"\s*\]",
                repl=" ]",
                string=span,
            )
            span = " ".join(span.split()).lower()
            vocab.add(span)
    return vocab

def _build_prompt(
    tokenizer: AutoTokenizer,
    caption: str,
    model_name: str,
) -> str:
    """Construct a chat-template prompt string for a single caption.

    This function builds the message list for the initial (non-retry)
    generation request and dispatches to :func:`_apply_template` for
    final formatting. Handles four cross-model compatibility concerns:

    1. **No System Role (Gemma-3, OLMo, Falcon)**: The system prompt is
       folded directly into the first user message, separated by a blank
       line, because these tokenizers raise `TemplateError` on a
       `"system"` role entry.
    2. **Qwen3 / Qwen3.5 / Qwen3.6**: `enable_thinking=False` is
       passed via `extra_kwargs` to suppress CoT token generation in
       non-thinking inference mode.
    3. **Large Llama-3 (70B or larger)**: A one-word assistant prefill
       (`"it"`) is appended as a trailing message to anchor generation
       to a caption-like continuation and suppress system-prompt
       rule-recitation.
    4. **Mistral-3.x**: No structural change to the message list is
       needed; :func:`_apply_template` handles the pre-tokenization path
       transparently.

    Parameters
    ----------
    tokenizer : AutoTokenizer
        Hugging Face tokenizer with `apply_chat_template` support.
    caption : str
        Lowercased original caption to paraphrase (the `{caption}`
        placeholder in `USER_PROMPT` is filled here).
    model_name : str
        HuggingFace model identifier, used for family detection via
        :func:`_has_system_role`, :func:`_is_qwen3_family`,
        :func:`_is_large_llama3`, and indirectly
        :func:`_is_mistral3_family`.

    Returns
    -------
    str
        Fully formatted prompt string, or a `_MISTRAL_SENTINEL`-prefixed
        JSON string encoding token IDs for Mistral-3.x models, ready to
        be passed directly to :func:`_generate_batch`.
    """
    user_content: str = USER_PROMPT.format(caption=caption)

    if _has_system_role(model_name):
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        if _is_large_llama3(model_name):
            
            # Append a one-word assistant prefill to anchor generation
            # and prevent the 70B model from reciting the system-prompt
            # rules.
            messages.append({"role": "assistant", "content": "it"})
    else:
        messages = [
            {
                "role": "user",
                "content": SYSTEM_PROMPT + "\n\n" + user_content,
            }
        ]

    extra_kwargs: Dict = (
        {"enable_thinking": False}
        if _is_qwen3_family(model_name)
        else {}
    )

    return _apply_template(
        tokenizer=tokenizer,
        messages=messages,
        model_name=model_name,
        extra_kwargs=extra_kwargs,
    )


@torch.inference_mode()
def _generate_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    temperature_override: Optional[float] = None,
) -> List[str]:
    """Tokenize, generate, decode, and normalize a batch of prompts.

    The complete inference pipeline for one batch:

    1. **Input preparation**: two paths depending on the prompt format:

       - *Mistral-3.x Pre-Tokenized Path*: Prompts beginning with
         `_MISTRAL_SENTINEL` carry a JSON-encoded token-ID list produced
         by :func:`_apply_template`. The IDs are decoded,
         right-truncated to `MAX_INPUT_TOKENS`, left-padded to a uniform
         length, and converted to tensors directly, bypassing the
         string-tokenization step.
       - *Standard Path*: Prompts are passed as strings to the tokenizer
         with left-padding, truncation at `MAX_INPUT_TOKENS`, and
         non-blocking host-to-device transfer.

    2. **EOS / Stop-Token Setup**: Model-family-specific end-of-turn
       tokens (`<|im_end|>` for Qwen/ChatML, `<|eot_id|>` for Llama-3)
       are resolved from the tokenizer vocabulary and appended to the
       EOS list. Falls back to `pad_token_id` when no EOS token can be
       found.
    3. **Token Healing Guard**: Token healing (rewinding by one token
       before generation to repair prefix-truncation artifacts) is
       enabled only for pure decoder-only causal language models where
       both a BOS and PAD token exist, and is disabled for Mistral-3.x,
       any Llama-3 family model, and any prompt that ends with the
       Llama-3 assistant-prefill anchor (which would otherwise be erased
       by healing).
    4. **Generation**: `model.generate` is called with the configured
       sampling hyperparameters (`DO_SAMPLE`, `TEMPERATURE` or
       *temperature_override*, `TOP_P`, `REPETITION_PENALTY`,
       `NO_REPEAT_NGRAM_SIZE`).
    5. **Decode and Normalize**: The newly generated tokens (after
       slicing off the prompt length, adjusted for token healing) are
       decoded with `skip_special_tokens=True` and each string is passed
       through :func:`_normalize_caption`.

    The model must already be loaded in `bfloat16` with
    `device_map="auto"`, so no runtime `autocast` context is needed.
    Non-blocking host-to-device transfer is used throughout to overlap
    CPU-to-GPU copies with GPU work.

    Parameters
    ----------
    model : AutoModelForCausalLM
        Loaded causal language model (`bfloat16`, `device_map="auto"`).
    tokenizer : AutoTokenizer
        Corresponding Hugging Face tokenizer.
    prompts : list of str
        List of fully formatted prompt strings. Strings that begin with
        `_MISTRAL_SENTINEL` carry a JSON-encoded token-ID list and
        bypass the string-encoding step entirely.
    temperature_override : float, optional
        When not `None`, replaces the global `TEMPERATURE` constant for
        this call only. Used by the similarity retry loop to gradually
        raise temperature across attempts.

    Returns
    -------
    list of str
        List of normalized generated caption strings (one per input
        prompt), in the same order as *prompts*.
    """
    
    # Detect Mistral pre-tokenized input (sentinel set in
    # `_apply_template`).
    _is_pretokenized: bool = (
        bool(prompts)
        and isinstance(prompts[0], str)
        and prompts[0].startswith(_MISTRAL_SENTINEL)
    )

    _sentinel_len: int = len(_MISTRAL_SENTINEL)

    if _is_pretokenized:
        _all_ids: List[List[int]] = [
            _json.loads(p[_sentinel_len:]) for p in prompts
        ]
        
        # Truncate each sequence to `MAX_INPUT_TOKENS` from the right.
        _all_ids = [ids[-MAX_INPUT_TOKENS:] for ids in _all_ids]
        _max_len: int = max(len(ids) for ids in _all_ids)
        
        # Fall back to `eos_token_id` when `pad_token_id` is unset.
        _pad_id: int = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        
        # Left-pad to uniform length (required for decoder-only batch
        # generation).
        _padded: List[List[int]] = [
            [_pad_id] * (_max_len - len(ids)) + ids for ids in _all_ids
        ]
        enc: Dict[str, torch.Tensor] = {
            "input_ids": torch.tensor(
                data=_padded,
                dtype=torch.long,
            ).to(device, non_blocking=True),
            "attention_mask": torch.tensor(
                data=[
                    [0] * (_max_len - len(ids)) + [1] * len(ids)
                    for ids in _all_ids
                ],
                dtype=torch.long,
            ).to(device, non_blocking=True)
        }
    else:
        tokenizer.padding_side = "left"
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )
        
        # Non-blocking transfer overlaps CPU-to-GPU copy with prior GPU
        # kernels.
        enc = {
            k: v.to(device, non_blocking=True)
            for k, v in enc.items()
        }

    # Build the EOS / stop-token list for this model family.
    _model_name_lower: str = MODEL_NAME.lower()
    _eos = tokenizer.eos_token_id
    
    # Guard against `None` `eos_token_id` (seen on some fast Qwen3
    # tokenizers).
    eos_ids: List[int] = (
        [t for t in _eos if t is not None]
        if isinstance(_eos, list)
        else ([_eos] if _eos is not None else [])
    )

    if any(tag in _model_name_lower for tag in ("qwen", "chatml")):
        _eot_token: Optional[str] = "<|im_end|>"
    elif any(tag in _model_name_lower for tag in ("llama-3", "llama3")):
        _eot_token = "<|eot_id|>"
    else:
        _eot_token = None  # `eos_token_id` is already correct for this
                           # family.

    if _eot_token is not None:
        _eot_id: int = tokenizer.convert_tokens_to_ids(_eot_token)
        if (
            _eot_id
            and _eot_id != tokenizer.unk_token_id
            and _eot_id not in eos_ids
        ):
            eos_ids.append(_eot_id)

    # Final fallback: if we still have no stop token, use
    # `pad_token_id`.
    if not eos_ids:
        _fallback: Optional[int] = tokenizer.pad_token_id
        if _fallback is not None:
            eos_ids = [_fallback]

    # Detect whether any prompt ends with the Llama-3 assistant-prefill
    # anchor. Using a word-boundary check (`\bit\b`) avoids false
    # positives on captions that happen to end with words like "exit",
    # "permit", etc.
    _has_assistant_prefill: bool = any(
        isinstance(p, str)
        and not p.startswith(_MISTRAL_SENTINEL)
        and bool(re.search(r"\bit\s*$", p.rstrip()))
        for p in prompts
    )
    
    _healing_safe: bool = (
        tokenizer.bos_token_id is not None
        and tokenizer.pad_token_id is not None
        and not _has_assistant_prefill
        and not _is_mistral3_family(MODEL_NAME)
        and not any(
            tag in MODEL_NAME.lower() for tag in ("llama-3", "llama3")
        )
    )

    out: torch.Tensor = model.generate(
        **enc,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=(
            (
                temperature_override
                if temperature_override is not None
                else TEMPERATURE
            )
            if DO_SAMPLE else None
        ),
        top_p=TOP_P if DO_SAMPLE else None,
        repetition_penalty=REPETITION_PENALTY,
        no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
        pad_token_id=eos_ids[0],
        eos_token_id=eos_ids,
        use_cache=True,
        token_healing=_healing_safe,
    )

    _prompt_len: int = enc["input_ids"].shape[1]
    
    # When `token_healing` is active, the model rewinds by one token
    # before generating, so the true new-token sequence starts one
    # position earlier.
    _gen_start: int = _prompt_len - (1 if _healing_safe else 0)
    gen: torch.Tensor = out[:, _gen_start:]

    texts: List[str] = tokenizer.batch_decode(
        gen,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return [_normalize_caption(t) for t in texts]


def _build_retry_prompt(
    tokenizer: AutoTokenizer,
    user_content: str,
    model_name: str,
) -> str:
    """Build a formatted retry prompt from a pre-constructed user
    message.

    A dedicated constructor for the three retry tiers (copy detection,
    bracket preservation, digit preservation) so that message-list
    construction, including system-role folding, Qwen3
    `enable_thinking` suppression, and the Llama-3 prefill anchor,
    is centralized here and does not need to be duplicated in each
    retry loop inside :func:`main`.

    The caller is responsible for composing *user_content* by appending
    any tier-specific instruction suffix to the base `USER_PROMPT`
    formatted with the original caption.

    Parameters
    ----------
    tokenizer : AutoTokenizer
        Hugging Face tokenizer with `apply_chat_template` support.
    user_content : str
        Fully composed user-turn string: the base
        `USER_PROMPT.format(caption=...)` plus any retry-specific suffix
        (e.g., `"\\n\\nCritical: your output MUST contain ..."`).
    model_name : str
        Hugging Face model identifier for family detection (same
        dispatch logic as :func:`_build_prompt`).

    Returns
    -------
    str
        Formatted prompt string (or `_MISTRAL_SENTINEL`-prefixed JSON
        for Mistral-3.x) ready for :func:`_generate_batch`.
    """
    messages: List[Dict[str, str]]
    if _has_system_role(model_name):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        if _is_large_llama3(model_name):
            messages.append({"role": "assistant", "content": "it"})
    else:
        messages = [
            {
                "role": "user",
                "content": SYSTEM_PROMPT + "\n\n" + user_content,
            }
        ]

    extra_kwargs: Dict = (
        {"enable_thinking": False}
        if _is_qwen3_family(model_name)
        else {}
    )
    return _apply_template(
        tokenizer=tokenizer,
        messages=messages,
        model_name=model_name,
        extra_kwargs=extra_kwargs,
    )


def _extract_brackets(text: str) -> List[str]:
    """Return all normalized bracket + suffix spans found in *text*.

    This function uses `_BRACKET_WITH_SUFFIX_RE` to find all
    traffic-sign and road-marking bracket annotations. Each matched span
    is normalized (exactly one space inside brackets, collapsed
    whitespace, lowercased) for consistent comparison against the
    bracket vocabulary and against the original caption's expected
    bracket set.

    Parameters
    ----------
    text : str
        Caption string to scan (original or generated).

    Returns
    -------
    list of str
        List of normalized bracket+suffix spans in document order
        (e.g., `["[ stop ] sign", "[ right lane must exit ] sign"]`).
        Returns an empty list if no bracket annotations are found.
    """
    results: List[str] = []
    for m in _BRACKET_WITH_SUFFIX_RE.finditer(text):
        span: str = re.sub(
            pattern=r"\[\s*",
            repl="[ ",
            string=m.group(0),
        )
        span = re.sub(
            pattern=r"\s*\]",
            repl=" ]",
            string=span,
        )
        span = " ".join(span.split()).lower()
        results.append(span)
    return results


def _correct_output_brackets(
    text: str,
    vocab: set,
    cutoff: float = 0.90,
) -> str:
    """Correct or remove bracket expressions in the model output.

    This function applies two sequential passes:

    - **Pass 1, Fix or Remove Bracket + Suffix Spans**: For each span
      matching `_BRACKET_WITH_SUFFIX_RE`, attempts an exact lookup in
      *vocab*, then a fuzzy match via `difflib.get_close_matches` at the
      given *cutoff*. If neither succeeds, the brackets are stripped but
      the inner text is preserved (e.g., `[ stop ] sign` -> `stop` when
      `"[ stop ] sign"` is absent from the vocabulary). False-positive
      substitutions (replacing a valid bracket with a wrong vocabulary
      entry) are considered worse than stripping, which is why *cutoff*
      is set conservatively at 0.90 (raised from an earlier value of
      0.82).
    - **Pass 2, Remove Remaining Bare Hallucinated Brackets**: Any
      remaining bracket expression not followed by `sign` or `marking`
      (i.e., not a traffic-sign annotation) is replaced by its inner
      text to remove hallucinated brackets injected by the model.

    Parameters
    ----------
    text : str
        Normalized model output string (already processed by
        :func:`_normalize_caption`).
    vocab : set of str
        Set of valid bracket+suffix spans from
        :func:`_build_bracket_vocabulary`.
    cutoff : float, default 0.90
        Minimum similarity ratio (0 to 1) for
        `difflib.get_close_matches`; higher values reduce false-positive
        substitutions at the cost of fewer corrections.

    Returns
    -------
    str
        String with bracket expressions either corrected to the nearest
        vocabulary entry or stripped (inner text preserved).
    """
    
    def _replace_with_suffix(m: re.Match) -> str:
        """Replacement callable for the Pass 1 `re.sub` call.

        Parameters
        ----------
        m : re.Match
            Match object for one bracket+suffix span.

        Returns
        -------
        str
            The exact vocabulary match, the closest fuzzy vocabulary
            match, or the bracket's inner text if neither is found.
        """
        raw: str = m.group(0)
        norm: str = re.sub(
            pattern=r"\[\s*",
            repl="[ ",
            string=raw,
        )
        norm = re.sub(
            pattern=r"\s*\]",
            repl=" ]",
            string=norm,
        )
        norm = " ".join(norm.split()).lower()

        if norm in vocab:
            return norm  # Exact hit; preserve as-is.

        matches: List[str] = get_close_matches(
            word=norm,
            possibilities=vocab,
            n=1,
            cutoff=cutoff,
        )
        if matches:
            return matches[0]  # Fuzzy hit; use closest vocab entry.

        # No match; strip brackets, keep inner text
        inner: re.Match | None = re.search(
            pattern=r"\[\s*(.*?)\s*\]",
            string=norm,
        )
        return inner.group(1).strip() if inner else ""

    # Pass 1: Fix/remove bracket + sign/marking suffix spans.
    text = _BRACKET_WITH_SUFFIX_RE.sub(_replace_with_suffix, text)

    # Pass 2: Remove remaining bare hallucinated brackets, keeping the
    # inner text (only matches brackets not followed by "sign(s)" or
    # "marking(s)").
    text = re.sub(
        r"\[\s*(.*?)\s*\](?!\s*(?:signs?|markings?))",
        lambda m: m.group(1).strip(),
        text
    )

    return text


def _extract_required_digits(text: str) -> List[str]:
    """Return all digit strings greater than 1 found in *text*.

    This function is used by the digit-preservation retry tier in
    :func:`main` to identify which numeric values in the original
    caption must be reproduced verbatim in the paraphrase. The digit `1`
    is excluded because the prompt rules allow writing `1` as `"a"`,
    `"an"`, or `"one"`, so its absence from the output is not a
    constraint violation.

    Parameters
    ----------
    text : str
        Caption string to scan (typically the lowercased original).

    Returns
    -------
    list of str
        List of digit substrings (e.g., `["2", "3", "10"]`) for all
        standalone integers greater than 1 found in *text*, in document
        order.
    """
    return [d for d in re.findall(r"\b\d+\b", text) if int(d) > 1]


def _compute_scores(
    embed_model: SentenceTransformer,
    scorer_obj: rouge_scorer.RougeScorer | None,
    embed_model_2: SentenceTransformer | None,
    text_a: str,
    text_b: str,
) -> Tuple[float, float]:
    """Compute Metric-1 cosine similarity and Metric-2 score between two
    strings.

    **Metric-1** is always the cosine similarity between sentence
    embeddings produced by *embed_model*
    (`sentence-transformers/paraphrase-mpnet-base-v2` by default).
    Embeddings are L2-normalized before encoding, so the cosine
    similarity reduces to a dot product.

    **Metric-2** is one of two modes, selected by `METRIC_2_MODEL_NAME`:

    - `"ROUGE-L"`: ROUGE-L F1 score computed by the pre-built
      *scorer_obj*. In this mode *embed_model_2* is `None`.
    - Any other value (e.g., `"BAAI/bge-large-en-v1.5"`): cosine
      similarity from a second, independent sentence-embedding model
      (*embed_model_2*). In this mode *scorer_obj* is `None`.

    Both scores are clamped to `[0, 1]` to guard against minor float32
    drift in dot products of normalized vectors. All embedding inference
    is performed under `torch.inference_mode` to prevent unnecessary
    gradient tracking and reduce memory pressure.

    Parameters
    ----------
    embed_model : SentenceTransformer
        Primary sentence-embedding model (Metric-1).
    scorer_obj : rouge_scorer.RougeScorer or None
        Initialized ROUGE scorer for ROUGE-L mode, or `None` when
        Metric-2 is an embedding model.
    embed_model_2 : SentenceTransformer or None
        Secondary sentence-embedding model (Metric-2), or `None` when
        Metric-2 is ROUGE-L.
    text_a : str
        Reference string (typically the normalized original caption).
    text_b : str
        Hypothesis string (typically the normalized generated caption).

    Returns
    -------
    tuple of float
        Tuple `(metric_1_score, metric_2_score)` with both values
        clamped to `[0.0, 1.0]`.
    """
    with torch.inference_mode():
        embs = embed_model.encode(
            [text_a, text_b],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        
        # Dot product of L2-normalized vectors equals cosine similarity.
        cos: float = float(torch.dot(embs[0], embs[1]).item())

    if METRIC_2_MODEL_NAME == "ROUGE-L":
        
        # ROUGE-L mode: Use the pre-built scorer object.
        metric_2: float = (
            scorer_obj.score(text_a, text_b)["rougeL"].fmeasure
        )
    else:
        
        # Embedding mode: Second cosine similarity.
        with torch.inference_mode():
            embs2 = embed_model_2.encode(
                [text_a, text_b],
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            metric_2: float = float(
                torch.dot(embs2[0], embs2[1]).item()
            )

    # Clamp to [0, 1]: float32 dot products of normalized vectors can
    # drift slightly outside this range due to rounding.
    return max(0.0, min(1.0, cos)), max(0.0, min(1.0, metric_2))


def _sim_floor(caption: str) -> float:
    """Return the adaptive Metric-1 cosine similarity floor for a
    caption.

    This function wraps :func:`_sigmoid_floor` with the Metric-1
    specific bounds `METRIC_1_FLOOR_MIN` and `METRIC_1_FLOOR_MAX`. The
    floor rises with caption length: short captions receive a stricter
    floor because surface-level word substitution alone would score high
    on a short sentence, while longer captions allow more paraphrase
    variation.

    Parameters
    ----------
    caption : str
        Normalized caption string (already processed by
        :func:`_normalize_caption`).

    Returns
    -------
    float
        Cosine similarity floor in
        `[METRIC_1_FLOOR_MIN, METRIC_1_FLOOR_MAX]`.
    """
    n: int = len(caption.split())
    return _sigmoid_floor(n, METRIC_1_FLOOR_MIN, METRIC_1_FLOOR_MAX)


def _metric_2_floor(caption: str) -> float:
    """Return the adaptive Metric-2 lower bound for a given caption.

    This function wraps :func:`_sigmoid_floor` with the Metric-2
    specific bounds `METRIC_2_FLOOR_MIN` and `METRIC_2_FLOOR_MAX`. The
    same length-adaptive logic as :func:`_sim_floor` applies: longer
    captions receive a lower floor than shorter ones.

    This function is used for both Metric-2 modes: a second embedding
    cosine similarity (`BAAI/bge-large-en-v1.5`) and ROUGE-L F1. The
    appropriate floor bounds for the configured mode are selected at
    module initialization via the `temp_float_1` / `temp_float_2`
    pattern in the `METRIC_2_MODEL_NAME` conditional block.

    Parameters
    ----------
    caption : str
        Normalized caption string (already processed by
        :func:`_normalize_caption`).

    Returns
    -------
    float
        Metric-2 floor in `[METRIC_2_FLOOR_MIN, METRIC_2_FLOOR_MAX]`.
    """
    n: int = len(caption.split())
    return _sigmoid_floor(n, METRIC_2_FLOOR_MIN, METRIC_2_FLOOR_MAX)

# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Main Workflow
# ----------------------------------------------------------------------

def main() -> None:
    """Run the end-to-end Stage 1 caption-paraphrasing workflow.

    This function orchestrates the full pipeline: loads the caption
    corpus, resolves and loads the tokenizer and causal or
    vision-language model (dispatching to
    :class:`Mistral3ForConditionalGeneration`,
    :class:`Qwen3_5MoeForConditionalGeneration`, or
    `AutoModelForCausalLM` depending on model family), loads the
    Metric-1 and Metric-2 scoring models, builds the global bracket
    vocabulary and all prompts, and iterates over the corpus in batches
    of `BATCH_SIZE`. For each caption, the four-tier retry loop (copy
    detection, bracket preservation, digit preservation, and dual-metric
    similarity gating; see :func:`_build_retry_prompt`,
    :func:`_correct_output_brackets`, :func:`_extract_required_digits`,
    and :func:`_compute_scores`) selects the best paraphrase candidate.
    Finally, writes `OUTPUT_CSV` (image, generated caption),
    `SIMILARITY_CSV` (image, Metric-1 cosine, Metric-2 score), and
    prints a formatted similarity report to standard output.

    Returns
    -------
    None
        This function has no return value; all outputs are written to
        disk (`OUTPUT_CSV`, `SIMILARITY_CSV`) or printed to standard
        output (the similarity report).
    """
    print(f"[INFO] INPUT_CSV = {INPUT_CSV}\n")
    print(f"[INFO] OUTPUT_CSV = {OUTPUT_CSV}\n")
    print(f"[INFO] MODEL_NAME = {MODEL_NAME}\n")

    df: pd.DataFrame = pd.read_csv(INPUT_CSV)
    df["image"] = df["image"].astype(str)
    df["caption"] = df["caption"].astype(str)

    # ------------------------------------------------------------------
    #  Local Snapshot Path
    # ------------------------------------------------------------------

    print(f"[INFO] Loading tokenizer: {MODEL_NAME}\n")
    HF_HUB_CACHE: str = os.environ.get(
        "HF_HUB_CACHE",
        default=os.path.join(
            os.path.expanduser("~"), ".cache", "huggingface", "hub"
        ),
    )
    LOCAL_MODEL_PATH: str = _resolve_local_model_path(
        model_name=MODEL_NAME,
        hf_hub_cache=HF_HUB_CACHE,
    )
    print(f"[INFO] Local model path: {LOCAL_MODEL_PATH}\n")

    # Only enforce local-only loading when we confirmed a real local
    # path exists; fall back to Hub downloads when no snapshot is
    # cached.
    _local_only: bool = os.path.isdir(LOCAL_MODEL_PATH)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------

    tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=LOCAL_MODEL_PATH,
        use_fast=True,
        local_files_only=_local_only,
        token=HF_TOKEN,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Required for correct batch
                                     # left-padding

    # Llama-3 header tokens are not always registered in
    # `all_special_ids` with the `TokenizersBackend` in
    # `tokenizers==0.22.x`, causing them to appear as visible text in
    # `batch_decode` output. Register them before the model is loaded so
    # we can call `resize_token_embeddings` once.
    _added_tokens: int = 0
    if any(tag in MODEL_NAME.lower() for tag in ("llama-3", "llama3")):
        _llama3_special: List[str] = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|eot_id|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|reserved_special_token_0|>",
        ]
        _missing: List[str] = [
            t for t in _llama3_special
            if t not in tokenizer.all_special_tokens
        ]
        if _missing:
            _added_tokens = tokenizer.add_special_tokens(
                {"additional_special_tokens": _missing}
            )
            print(
                f"[INFO] Registered {len(_missing)} missing Llama-3 "
                f"special tokens ({_added_tokens} actually added).\n"
            )

    print(f"[INFO] Tokenizer class: {type(tokenizer).__name__}\n")
    print(f"[INFO] Vocab size: {tokenizer.vocab_size}\n")
    if hasattr(tokenizer, "is_fast"):
        print(f"[INFO] Is fast: {tokenizer.is_fast}\n")

    # ------------------------------------------------------------------
    
    # ------------------------------------------------------------------
    # Language Model
    # ------------------------------------------------------------------

    # Select the concrete model class.
    # Notes:
    # - Mistral-Small-3.x -> `Mistral3ForConditionalGeneration` (VLM;
    #   not registered in the AutoModel causal-LM mapping).
    # - Qwen3.5-MoE -> `Qwen3_5MoeForConditionalGeneration`. Only models
    #   whose names contain "moe" or "qwen3.5-moe" are routed here.
    #   Qwen3.6-35B-A3B is a *dense* Qwen3 model, so it falls through to
    #   `AutoModelForCausalLM`.
    # - All others (Llama-3.3-70B, Qwen3-32B, Qwen3.6-35B-A3B, etc.) ->
    #   `AutoModelForCausalLM`.
    _mn_lower: str = MODEL_NAME.lower()
    _model_cls: type
    
    if _is_mistral3_family(MODEL_NAME):
        _model_cls = Mistral3ForConditionalGeneration
    elif any(tag in _mn_lower for tag in ("qwen3_5moe", "qwen3.5-moe")):
        
        # Only true Qwen3.5-MoE variants use this class.
        _model_cls = Qwen3_5MoeForConditionalGeneration
    else:
        # Covers Llama-3.3-70B, Qwen3-32B, Qwen3.6-35B-A3B, and any
        # future AutoModel-compatible model.
        _model_cls = AutoModelForCausalLM

    # Select attention implementation per model class.
    # Transformers 5.6.0 FlashAttention-2 (FA2) integration status per
    # family:
    # - Llama-3 ("sdpa"): The FA2 kernel is stable for Llama-3 in
    #   flash_attn 2.8.x, but sdpa is used regardless (see note below).
    # - Qwen3 dense ("sdpa"): The FA2 path unconditionally calls
    #   `s_aux.to(query.dtype)`, which raises
    #   `AttributeError: "NoneType"` during text-only inference (`s_aux`
    #   is `None` when no labels are passed). Bug confirmed in
    #   transformers==5.6.0 / flash_attn==2.8.3. Use "sdpa" until an
    #   upstream fix is released.
    # - Qwen3.5-MoE ("eager"): same `s_aux` bug, plus the sparse MoE
    #   kernel is incompatible with the FA2 dispatcher.
    # - Mistral3 VLM ("sdpa"): Cross-attention layers are not fully
    #   supported by FA2 in Transformers 5.x.
    # "sdpa" (`torch.nn.functional.scaled_dot_product_attention`) is
    # always safe and available in PyTorch 2.11.0; it uses
    # FlashAttention internally on Ampere+ GPUs when inputs are
    # compatible, giving most of the speed benefit without the FA2
    # integration bugs above.
    _ATTN_IMPL: Dict[str, str] = {
        "Mistral3ForConditionalGeneration": "sdpa",
        "Qwen3_5MoeForConditionalGeneration": "eager",
        "AutoModelForCausalLM": "sdpa",
    }
    
    attn_impl: str = _ATTN_IMPL.get(_model_cls.__name__, "sdpa")

    print(
        f"[INFO] Loading LLM: {MODEL_NAME} "
        f"({_model_cls.__name__}, attn=\"{attn_impl}\")\n"
    )
    model = _model_cls.from_pretrained(
        pretrained_model_name_or_path=LOCAL_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attn_impl,
        local_files_only=_local_only,
        token=HF_TOKEN,
    )
    model.eval()

    # Resize embeddings if new special tokens were registered above. It
    # must be called after from_pretrained so the embedding matrix
    # exists.
    if _added_tokens > 0:
        model.resize_token_embeddings(len(tokenizer))
        print(
            f"[INFO] Resized token embeddings to {len(tokenizer)} "
            f"(+{_added_tokens} tokens)\n"
        )

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Embedding Model (Metric-1) and Metric-2 (Embedding or ROUGE-L)
    # ------------------------------------------------------------------

    print(
        "[INFO] Loading Metric-1 embedding model: "
        f"{METRIC_1_MODEL_NAME}\n"
    )
    embed_model: SentenceTransformer = SentenceTransformer(
        model_name_or_path=METRIC_1_MODEL_NAME,
        device=str(device),
    )
    
    # Set the underlying transformer to eval mode explicitly.
    embed_model[0].auto_model.eval()

    embed_model_2: Optional[SentenceTransformer] = None
    rouge_scorer_obj: Optional[rouge_scorer.RougeScorer] = None

    if METRIC_2_MODEL_NAME == "ROUGE-L":
        print("[INFO] Metric-2 mode: ROUGE-L\n")
        rouge_scorer_obj = rouge_scorer.RougeScorer(
            rouge_types=["rougeL"],
            use_stemmer=False,
        )
    else:
        print(
            "[INFO] Loading Metric-2 embedding model: "
            f"{METRIC_2_MODEL_NAME}\n"
        )
        embed_model_2 = SentenceTransformer(
            model_name_or_path=METRIC_2_MODEL_NAME,
            device=str(device),
        )
        embed_model_2[0].auto_model.eval()
    
    # ------------------------------------------------------------------

    print(f"[INFO] Max similarity retries: {RETRY_IF_LOW_METRIC}\n")
    print(f"[INFO] DO_SAMPLE: {DO_SAMPLE}\n")
    if DO_SAMPLE:
        print(f"[INFO] TEMPERATURE: {TEMPERATURE}\n")

    # Lowercase input captions to reduce trivial copying by the model.
    captions: List[str] = [c.lower() for c in df["caption"].tolist()]

    # Build global bracket vocabulary from all original captions.
    BRACKET_VOCAB: set = _build_bracket_vocabulary(captions)
    print(
        "[INFO] Bracket vocabulary: "
        f"{len(BRACKET_VOCAB)} unique expressions\n"
    )
    print(f"[INFO] Bracket sample: {sorted(BRACKET_VOCAB)[:8]}\n")

    # Pre-build all prompts once; it avoids redundant tokenizer calls in
    # the loop.
    prompts: List[str] = [
        _build_prompt(
            tokenizer=tokenizer,
            caption=c,
            model_name=MODEL_NAME,
        ) for c in captions
    ]

    generated: List[str] = [""] * len(prompts)
    similarities_cos: List[float] = [0.0] * len(prompts)
    similarities_m2: List[float] = [0.0] * len(prompts)

    total_batches: int = math.ceil(len(prompts) / BATCH_SIZE)
    batch_counter: int = 0

    for start in range(0, len(prompts), BATCH_SIZE):
        batch_counter += 1
        end: int = min(start + BATCH_SIZE, len(prompts))
        print(
            f"[INFO] Processing batch {batch_counter}/{total_batches} "
            f"(prompts {start}--{end - 1}) ...\n"
        )

        batch_prompts: List[str] = prompts[start:end]
        batch_caps: List[str] = captions[start:end]

        # Initial generation for the whole batch.
        batch_out: List[str] = _generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=batch_prompts,
        )

        for i in range(len(batch_out)):
            orig_i: str = _normalize_caption(batch_caps[i])
            global_i: int = start + i  # Absolute index into result
                                       # lists.
            best_out_i: str = batch_out[i]  # Best candidate across all
                                            # sim-retry attempts.
            best_cos_i: float = 0.0
            best_m2_i: float = 0.0
            best_bottleneck: float = 0.0

            for sim_attempt in range(RETRY_IF_LOW_METRIC + 1):

                # Fresh single-item re-generation on every sim-retry
                # after attempt 0.
                if sim_attempt == 0:
                    out_i: str = batch_out[i]
                    
                else:
                    
                    # Raise temperature slightly on each retry to
                    # encourage diversity.
                    sim_temperature: float = min(
                        TEMPERATURE + 0.15 * sim_attempt, 0.95
                    )
                    
                    out_i = _generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=[prompts[global_i]],
                        temperature_override=sim_temperature,
                    )[0]

                # ------------------------------------------------------
                # Retry Tier 1: Copy Detection
                # ------------------------------------------------------
                
                # Rebuild the prompt with an explicit "do not copy"
                # instruction if the output is identical to the
                # normalized original.
                copy_tries: int = 0
                while copy_tries < RETRY_IF_COPY and out_i == orig_i:
                    user_content_retry: str = (
                        USER_PROMPT.format(caption=batch_caps[i])
                        + "\n\nImportant: Do not copy the original; "
                        "rephrase it with different wording in "
                        "American English."
                    )
                    retry_prompt: str = _build_retry_prompt(
                        tokenizer=tokenizer,
                        user_content=user_content_retry,
                        model_name=MODEL_NAME,
                    )
                    out_i = _generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=[retry_prompt],
                    )[0]
                    copy_tries += 1
                    
                # ------------------------------------------------------

                # ------------------------------------------------------
                # Retry Tier 2: Bracket Preservation + Injection Guard
                # ------------------------------------------------------
                
                expected_brackets: List[str] = _extract_brackets(
                    text=batch_caps[i],
                )
                bracket_tries: int = 0
                while bracket_tries < RETRY_IF_COPY:
                    out_i = _correct_output_brackets(
                        text=out_i,
                        vocab=BRACKET_VOCAB,
                    )
                    output_brackets: List[str] = _extract_brackets(
                        text=out_i,
                    )
                    missing: List[str] = [
                        b
                        for b in expected_brackets
                        if b not in out_i
                    ]
                    injected: List[str] = [
                        b
                        for b in output_brackets
                        if b not in expected_brackets
                    ]

                    if not missing and not injected:
                        break

                    retry_msg: str = USER_PROMPT.format(
                        caption=batch_caps[i],
                    )
                    if missing:
                        retry_msg += (
                            "\n\nCritical: your output MUST contain "
                            "these exact bracketed sign names "
                            f"verbatim: {' , '.join(missing)}"
                        )
                    if injected:
                        retry_msg += (
                            "\n\nCritical: do NOT add square brackets "
                            "to content that was not bracketed in the "
                            "original. Remove these injected "
                            f"brackets: {' , '.join(injected)}"
                        )
                    retry_prompt = _build_retry_prompt(
                        tokenizer=tokenizer,
                        user_content=retry_msg,
                        model_name=MODEL_NAME,
                    )
                    out_i = _generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=[retry_prompt],
                    )[0]
                    bracket_tries += 1
                    
                # ------------------------------------------------------

                # ------------------------------------------------------
                # Retry Tier 3: Digit Preservation
                # ------------------------------------------------------
                
                required_digits: List[str] = _extract_required_digits(
                    text=batch_caps[i],
                )
                digit_tries: int = 0
                while digit_tries < RETRY_IF_COPY and required_digits:
                    missing_digits: List[str] = [
                        d
                        for d in required_digits
                        if not re.search(
                            pattern=rf"\b{re.escape(d)}\b",
                            string=out_i,
                        )
                    ]
                    if not missing_digits:
                        break
                    digit_msg: str = (
                        USER_PROMPT.format(caption=batch_caps[i])
                        + "\n\nCritical: Your output MUST contain "
                        "these exact "
                        f"digit(s): {' , '.join(missing_digits)} - do "
                        "not convert them to words."
                    )
                    retry_prompt = _build_retry_prompt(
                        tokenizer=tokenizer,
                        user_content=digit_msg,
                        model_name=MODEL_NAME,
                    )
                    out_i = _generate_batch(
                        model=model,
                        tokenizer=tokenizer,
                        prompts=[retry_prompt],
                    )[0]
                    digit_tries += 1
                
                out_i = _correct_output_brackets(
                    text=out_i,
                    vocab=BRACKET_VOCAB,
                )
                
                # ------------------------------------------------------

                # ------------------------------------------------------
                # Retry Tier 4: Similarity Gating (Cosine + Metric-2)
                # ------------------------------------------------------
                
                cos_i: float
                m2_i: float
                cos_i, m2_i = _compute_scores(
                    embed_model=embed_model,
                    scorer_obj=rouge_scorer_obj,
                    embed_model_2=embed_model_2,
                    text_a=orig_i,
                    text_b=out_i,
                )

                cos_floor: float = _sim_floor(caption=orig_i)
                m2_floor: float = _metric_2_floor(caption=orig_i)

                # Unanimous gate: BOTH metrics must independently
                # satisfy their own floor and ceiling to count as a
                # passing candidate.
                cos_ok: bool = cos_floor <= cos_i <= METRIC_MAX
                m2_ok: bool = m2_floor <= m2_i <= METRIC_MAX
                passed: bool = cos_ok and m2_ok

                # Track the best candidate by the bottleneck (weakest)
                # metric.
                _cos_denom: float = max(METRIC_MAX - cos_floor, 1e-8)
                _m2_denom: float = max(METRIC_MAX - m2_floor, 1e-8)
                cos_norm_i: float = (cos_i - cos_floor) / _cos_denom
                m2_norm_i: float = (m2_i - m2_floor) / _m2_denom
                bottleneck_i: float = min(cos_norm_i, m2_norm_i)
                if bottleneck_i > best_bottleneck:
                    best_bottleneck = bottleneck_i
                    best_cos_i = cos_i
                    best_m2_i = m2_i
                    best_out_i = out_i

                if passed:
                    break

                # Log which gate(s) failed.
                m2_label: str = (
                    "ROUGE-L"
                    if METRIC_2_MODEL_NAME == "ROUGE-L"
                    else "cos2"
                )
                if sim_attempt < RETRY_IF_LOW_METRIC:
                    failing: List[str] = []
                    if not cos_ok:
                        failing.append(
                            f"cos = {cos_i:.4f} < {cos_floor:.4f}"
                            if cos_i < cos_floor
                            else (
                                f"cos = {cos_i:.4f} > {METRIC_MAX} "
                                f"(near-copy)"
                            )
                        )
                    if not m2_ok:
                        failing.append(
                            f"{m2_label} = {m2_i:.4f} < {m2_floor:.4f}"
                            if m2_i < m2_floor
                            else (
                                f"{m2_label} = {m2_i:.4f} > "
                                f"{METRIC_MAX} (near-copy)"
                            )
                        )
                    print(
                        f"[WARNING] caption {global_i}: "
                        f"{' | '.join(failing)} || {out_i} || "
                        "- retrying "
                        f"({sim_attempt + 1}/{RETRY_IF_LOW_METRIC})\n"
                    )
                else:
                    print(
                        f"[WARNING] caption {global_i}: did not pass "
                        "unanimous gate after "
                        f"{RETRY_IF_LOW_METRIC + 1} attempts; keeping "
                        f"best (cos = {best_cos_i:.4f}, "
                        f"{m2_label} = {best_m2_i:.4f}).\n"
                    )
                # ------------------------------------------------------

            # Commit the best candidate for this item.
            batch_out[i] = best_out_i
            similarities_cos[global_i] = best_cos_i
            similarities_m2[global_i] = best_m2_i

        generated[start:end] = batch_out
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # ------------------------------------------------------------------
    
    # ------------------------------------------------------------------
    # OUTPUT_CSV (image, generated caption)
    # ------------------------------------------------------------------
    
    assert len(generated) == len(df), (
        f"Length mismatch: generated={len(generated)}, df={len(df)}\n"
    )
    with open(
        file=OUTPUT_CSV,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["image", "caption"])
        for img, cap in zip(df["image"].tolist(), generated):
            writer.writerow([img, cap])
    print(f"[INFO] Generated captions written to: {OUTPUT_CSV}\n")

    # ------------------------------------------------------------------
    
    # ------------------------------------------------------------------
    # SIMILARITY_CSV (image, cosine_similarity, metric_2)
    # ------------------------------------------------------------------
    
    _m2_col: str = (
        "rouge_l"
        if METRIC_2_MODEL_NAME == "ROUGE-L"
        else "cosine_similarity_2"
    )
    with open(
        file=SIMILARITY_CSV,
        mode="w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["image", "cosine_similarity", _m2_col])
        for img, cos_val, m2_val in zip(
            df["image"].tolist(),
            similarities_cos,
            similarities_m2,
        ):
            writer.writerow([img, f"{cos_val:.6f}", f"{m2_val:.6f}"])
    print(f"[INFO] Similarity scores written to: {SIMILARITY_CSV}\n")

    # ------------------------------------------------------------------
    
    # ------------------------------------------------------------------
    # Similarity Report (Metric-1 + Metric-2)
    # ------------------------------------------------------------------

    _n: int = len(similarities_cos)
    _cos_sorted: List[float] = sorted(similarities_cos)
    _m2_sorted: List[float] = sorted(similarities_m2)

    _cos_floors: List[float] = [_sim_floor(c) for c in generated]
    _m2_floors: List[float] = [_metric_2_floor(c) for c in generated]

    _below_cos: int = sum(
        1 for s, f in zip(similarities_cos, _cos_floors) if s < f
    )
    _below_m2: int = sum(
        1 for s, f in zip(similarities_m2, _m2_floors) if s < f
    )
    _below_both: int = sum(
        1 for cs, cf, ms, mf in zip(
            similarities_cos, _cos_floors, similarities_m2, _m2_floors
        )
        if cs < cf and ms < mf
    )

    _m2_label: str = (
        "ROUGE-L F1          " if METRIC_2_MODEL_NAME == "ROUGE-L"
        else "Cosine Similarity 2 "
    )
    
    
    def _pct(k: int) -> str:
        """Format an integer count as a percentage string of `_n`.

        Convenience formatter used exclusively inside :func:`main` for
        the similarity report. Returns `"N/A"` when `_n` is zero to
        avoid division by zero.

        Notes
        -----
        Relies on `_n` as a free variable defined in the enclosing scope
        (:func:`main`). This function should not be called outside
        :func:`main`.

        Parameters
        ----------
        k : int
            Count to format.

        Returns
        -------
        str
            String of the form `"k (P.P%)"` where P is the percentage of
            *k* relative to `_n`, or `"N/A"` if `_n == 0`.
        """
        return f"{k} ({100 * k / _n:.1f}%)" if _n > 0 else "N/A"


    def _p(
        sorted_vals: List[float],
        q: float,
    ) -> float:
        """Return the value at quantile *q* of a pre-sorted list.

        Simple nearest-rank quantile lookup. The rank is clamped to
        valid list indices, so `q=0.0` returns the minimum and `q=1.0`
        returns the maximum regardless of list length.

        Used exclusively inside :func:`main` for the similarity report
        (P05, median, P95 statistics).

        Parameters
        ----------
        sorted_vals : list of float
            Pre-sorted list of floats (ascending).
        q : float
            Quantile in `[0, 1]` (e.g., 0.05 for P05, 0.50 for the
            median).

        Returns
        -------
        float
            The value at the nearest rank corresponding to quantile *q*.
        """
        return sorted_vals[
            max(0, min(len(sorted_vals) - 1, int(q * len(sorted_vals))))
        ]


    _sep: str = "-" * 60
    print(f"\n{_sep}")
    print("SIMILARITY REPORT")
    print(_sep)
    print(f"  Metric-1 model : {METRIC_1_MODEL_NAME}")
    print(f"  Metric-2       : {METRIC_2_MODEL_NAME}")
    print(f"  Captions       : {_n}")
    print(_sep)
    print(
        f"  Metric-1 Cosine Similarity  "
        f"[{METRIC_1_FLOOR_MIN:.2f} \u2013 {METRIC_1_FLOOR_MAX:.2f}]"
    )
    print(_sep)
    print(f"  Mean     : {sum(_cos_sorted) / _n:.4f}" if _n else "  Mean     : N/A")
    print(f"  Min      : {_cos_sorted[0]:.4f}"         if _n else "  Min      : N/A")
    print(f"  P05      : {_p(_cos_sorted, 0.05):.4f}")
    print(f"  Median   : {_p(_cos_sorted, 0.50):.4f}")
    print(f"  P95      : {_p(_cos_sorted, 0.95):.4f}")
    print(f"  Max      : {_cos_sorted[-1]:.4f}"        if _n else "  Max      : N/A")
    print(f"  Below floor : {_pct(_below_cos)}")
    print(_sep)
    print(
        f"  Metric-2 {_m2_label}"
        f"[{METRIC_2_FLOOR_MIN:.2f} \u2013 {METRIC_2_FLOOR_MAX:.2f}]"
    )
    print(_sep)
    print(f"  Mean     : {sum(_m2_sorted) / _n:.4f}"  if _n else "  Mean     : N/A")
    print(f"  Min      : {_m2_sorted[0]:.4f}"          if _n else "  Min      : N/A")
    print(f"  P05      : {_p(_m2_sorted, 0.05):.4f}")
    print(f"  Median   : {_p(_m2_sorted, 0.50):.4f}")
    print(f"  P95      : {_p(_m2_sorted, 0.95):.4f}")
    print(f"  Max      : {_m2_sorted[-1]:.4f}"         if _n else "  Max      : N/A")
    print(f"  Below floor : {_pct(_below_m2)}")
    print(_sep)
    print(f"  Below both floors : {_pct(_below_both)}")
    print(f"{_sep}\n")
    
    # ------------------------------------------------------------------

# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
