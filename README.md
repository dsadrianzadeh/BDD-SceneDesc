# BDD-SceneDesc

BDD-SceneDesc is a dataset of natural-language scene descriptions for 1,000 driving images from BDD100K. Each image has 10 human-written captions, written from the position of the ego-vehicle driver. The dataset also contains three ranked sets of paraphrases of these captions (R1, R2, and R3), produced by a four-stage pipeline of local large language models (LLMs), automatic repair, embedding-based ranking, and rule-based validation.

This repository contains the code of that pipeline. The dataset itself is not stored here; it is available for non-commercial research under a data use agreement (see [Obtaining the dataset](#obtaining-the-dataset)).

The dataset and the pipeline are described in the papers listed under [Citation](#citation).

## Repository contents

```text
BDD-SceneDesc/
├── src/
│   ├── stage_1_paraphrase_captions.py        # Stage 1: LLM paraphrasing and four-tier quality gate
│   ├── stage_2a_clean_captions.py            # Stage 2a: surface repair with GPT-4o mini
│   ├── stage_2b_evaluate_paraphrases.py      # Stage 2b: rescoring with two embedding models
│   ├── stage_3_rank_captions.py              # Stage 3: ranking and the sets R1, R2, R3
│   └── stage_4_validate_and_fix_captions.py  # Stage 4: rule-based validation and flagging
├── CITATION.cff
├── job_stage_1_paraphrase.sh                 # SLURM job script for Stage 1
├── LICENSE                                   # MIT License (code only)
├── README.md
└── requirements.txt
```

## Obtaining the dataset

The dataset is shared for non-commercial research and teaching under a data use agreement. To request access:

1. Download the data use agreement: `DATA_USE_AGREEMENT.pdf` <!-- TODO: add the file to the repository and link it here. -->
2. Read, complete, and sign it.
3. Email the signed agreement to <!-- TODO: contact email address --> from an institutional email address.

After the agreement is approved, you receive access to a shared folder with the dataset.

### What the dataset contains

- The 1,000 BDD100K images, with their split into 800 training, 100 validation, and 100 test images, under the BDD100K license.
- The human-written captions and the eight caption files used in the experiments (see below).
- The outputs of every pipeline stage, so that each paraphrase can be traced back to its source, including the manually corrected rows of Stage 4.
- The list of Flickr30k images used as auxiliary training data in the cross-entropy stage. The Flickr30k images and captions themselves are not included; obtain them from the official Flickr30k source under its terms of use.

<!-- TODO: confirm that the shared folder contains exactly the items listed above. -->

### Caption files

The papers refer to the caption files by variant name.

| Variant | File | Captions per image | Content |
| --- | --- | --- | --- |
| V1 | `captions_primary.csv` | 10 | Human-written captions |
| V2 | `captions_primary_F.csv` | 9 | V1 without the generic first caption of each image |
| V3 | `captions_primary_P.csv` | 10 | V1 without the final period of each caption |
| V4 | `captions_primary_P_F.csv` | 9 | V2 and V3 combined |
| AV1 | `captions_primary_aug.csv` | 40 | V1 and the paraphrase sets R1, R2, and R3 |
| AV2 | `captions_primary_aug_F.csv` | 39 | AV1 without the generic first caption of each image |
| AV3 | `captions_primary_aug_P.csv` | 40 | AV1 without the final period of each caption |
| AV4 | `captions_primary_aug_P_F.csv` | 39 | AV2 and AV3 combined |

## Paraphrasing pipeline

| Stage | Script | What it does |
| --- | --- | --- |
| 1 | `stage_1_paraphrase_captions.py` | Generates one paraphrase per human caption with a local LLM and checks it with a four-tier quality gate (copy detection, bracket preservation, digit preservation, and a dual-metric similarity gate with a length-adaptive floor) |
| 2a | `stage_2a_clean_captions.py` | Repairs the surface form of the paraphrases with GPT-4o mini through the OpenAI Batch API |
| 2b | `stage_2b_evaluate_paraphrases.py` | Rescores each paraphrase against its human caption with two sentence-embedding models |
| 3 | `stage_3_rank_captions.py` | Ranks the eight candidates for each caption by their mean similarity and forms the sets R1, R2, and R3 |
| 4 | `stage_4_validate_and_fix_captions.py` | Applies deterministic formatting rules and flags rows for review |

Only Stage 1 processes the human-written captions with an LLM, and it runs locally. Stage 2a, the only stage that uses an external service, receives the generated paraphrases, not the human-written captions.

The rows flagged in Stage 4 were corrected manually. Rerunning the pipeline therefore reproduces the flags but not these manual corrections; the corrected files are part of the dataset.

### Stage 1 runs

Stage 1 was run eight times: four LLMs, each with two prompt versions (v1 and v2). All runs used the same decoding and quality-gate settings, which are set in `job_stage_1_paraphrase.sh`.

| Run | Model | Prompt | Batch size | GPUs (H100 80 GB) | Run time (h:mm:ss) |
| --- | --- | --- | --- | --- | --- |
| L-v1 | `meta-llama/Llama-3.3-70B-Instruct` | v1 | 16 | 2 | 4:51:44 |
| L-v2 | `meta-llama/Llama-3.3-70B-Instruct` | v2 | 16 | 2 | 2:57:54 |
| Q-v1 | `Qwen/Qwen3-32B` | v1 | 32 | 1 | 2:46:04 |
| Q-v2 | `Qwen/Qwen3-32B` | v2 | 32 | 1 | 2:14:02 |
| M-v1 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | v1 | 32 | 1 | 1:23:26 |
| M-v2 | `mistralai/Mistral-Small-3.2-24B-Instruct-2506` | v2 | 32 | 1 | 1:00:03 |
| MoE-v1 | `Qwen/Qwen3.6-35B-A3B` | v1 | 64 | 1 | 1:33:41 |
| MoE-v2 | `Qwen/Qwen3.6-35B-A3B` | v2 | 64 | 1 | 1:29:56 |

<!-- TODO: confirm the GPU count of the Q, M, and MoE runs. -->

## License

The code in this repository is released under the [MIT License](LICENSE).

The MIT License does not cover the dataset. The captions, paraphrases, and pipeline outputs are available only under the data use agreement described in [Obtaining the dataset](#obtaining-the-dataset).

## Third-party terms

- The images belong to BDD100K and are distributed under the BDD100K license.
- Built with Llama. Some paraphrases were generated with Llama-3.3-70B-Instruct, which is licensed under the Llama 3.3 Community License. If you use these paraphrases to create, train, fine-tune, or otherwise improve an AI model that you distribute or make available, that license requires the model name to begin with "Llama".
- Other paraphrases were generated with Qwen3-32B, Mistral-Small-3.2-24B-Instruct-2506, and Qwen3.6-35B-A3B and repaired with GPT-4o mini; their terms of use also apply.
- The code downloads models from Hugging Face; each model is governed by its own license.

## Citation

If you use the dataset, the paraphrases, or the code, please cite the following papers, and cite BDD100K for the images. GitHub also offers these references under "Cite this repository", from `CITATION.cff`.

```bibtex
@inproceedings{2020_Yu_BDD100K,
    address = {Seattle, WA, USA},
    title = {{BDD100K}: {A} {Diverse} {Driving} {Dataset} for {Heterogeneous} {Multitask} {Learning}},
    copyright = {https://ieeexplore.ieee.org/Xplorehelp/downloads/license-information/IEEE.html},
    isbn = {978-1-7281-7168-5},
    shorttitle = {{BDD100K}},
    url = {https://ieeexplore.ieee.org/document/9156329/},
    doi = {10.1109/CVPR42600.2020.00271},
    booktitle = {2020 {IEEE}/{CVF} {Conference} on {Computer} {Vision} and {Pattern} {Recognition} ({CVPR})},
    publisher = {IEEE},
    author = {Yu, Fisher and Chen, Haofeng and Wang, Xin and Xian, Wenqi and Chen, Yingying and Liu, Fangchen and Madhavan, Vashisht and Darrell, Trevor},
    month = jun,
    year = {2020},
    pages = {2633--2642},
}

@misc{2026_SadrianZadeh,
    title = {Vision-{Based} {Natural} {Language} {Scene} {Understanding} for {Autonomous} {Driving}: {An} {Extended} {Dataset} and a {New} {Model} for {Traffic} {Scene} {Description} {Generation}},
    copyright = {arXiv.org perpetual, non-exclusive license},
    shorttitle = {Vision-{Based} {Natural} {Language} {Scene} {Understanding} for {Autonomous} {Driving}},
    url = {https://arxiv.org/abs/2601.14438},
    doi = {10.48550/ARXIV.2601.14438},
    publisher = {arXiv},
    author = {Sadrian Zadeh, Danial and Basir, Otman A. and Moshiri, Behzad},
    year = {2026},
    note = {arXiv:2601.14438v1},
    keywords = {Artificial Intelligence (cs.AI), FOS: Computer and information sciences, Machine Learning (cs.LG), Computer Vision and Pattern Recognition (cs.CV), Computation and Language (cs.CL)},
}

@inproceedings{2026_SadrianZadeh_SCSTB,
    address = {Montreal, QC, Canada},
    title = {{SCST}-{Based} {Advantage} {Exploitation} for {Captioning}: {An} {Application} in {Traffic} {Scene} {Understanding}},
    copyright = {https://ieeexplore.ieee.org/Xplorehelp/downloads/license-information/IEEE.html},
    isbn = {979-8-3315-8840-3},
    shorttitle = {{SCST}-{Based} {Advantage} {Exploitation} for {Captioning}},
    url = {https://ieeexplore.ieee.org/document/11610500/},
    doi = {10.1109/CCECE68150.2026.11610500},
    booktitle = {2026 {IEEE} {Canadian} {Conference} on {Electrical} and {Computer} {Engineering} ({CCECE})},
    publisher = {IEEE},
    author = {Sadrian Zadeh, Danial and Moshiri, Behzad and Basir, Otman A.},
    month = may,
    year = {2026},
    pages = {794--801},
}

@article{TODO_key_PRL,
    title = {TODO},
    author = {Sadrian Zadeh, Danial and TODO},
    journal = {Pattern Recognition Letters},
    year = {2026},
    note = {TODO: under review, arXiv identifier, or DOI},
}
```

## Contact

<!-- TODO: name and email address, or "open an issue". -->
