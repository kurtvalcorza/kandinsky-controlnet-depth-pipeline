# Kandinsky 2.2 ControlNet-depth Pipeline

DIMER-oriented pipeline for **Kandinsky 2.2 ControlNet-depth** (`kandinsky-community/kandinsky-2-2-controlnet-depth`,
the 1.25 B-parameter hint-conditioned UNet diffusion model): a photograph becomes a depth hint, and a prompt plus that
hint becomes a 512 × 512 image whose content follows the words and whose layout follows the photograph. The decoder is
pinned to an immutable Hugging Face commit together with the shared `kandinsky-community/kandinsky-2-2-prior`, the
depth estimator `Intel/dpt-large` and a CLIP scorer for evaluation. The repository exposes depth-conditioned
generation, a held-out denoising-loss, CLIP and depth-fidelity evaluation, a captioned-image contract with explicit
limits, a bounded LoRA fine-tuning contract with a portable safetensors adapter, a `MODEL_CARD.md` at DIMER Model
Card Specification 1.2, and a standalone, guided `E2E` tutorial at DIMER Notebook Specification 2.2.

## Upstream alignment

- Model: `kandinsky-community/kandinsky-2-2-controlnet-depth`
- Revision: `08632524a2b7e3bed39a7901d92cdd07e37544d0` — the head of the upstream repository's **open, unmerged
  pull request #5** (safetensors conversion by patrickvonplaten). The upstream `main` branch
  (`4ecd717e8c9086cf4a16ca28b64894f70a42cd08`) ships only pickled `.bin` weights, which this package never loads.
  The conversion is bit-identical to `main` (checked by `tools/verify_conversion.py`; see `docs/WEIGHTS.md`).
- Prior: `kandinsky-community/kandinsky-2-2-prior` at `9fc51ad5732afc5d031724219d22e6c42179c5a8`
- Depth estimator: `Intel/dpt-large` at `bc15f29aa3a80d532f2ed650b5e16ac48d8958f9`, the `transformers` 5.20.2
  `depth-estimation` default, loaded explicitly by id and revision
- Scorer: `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` at `1a25a446712ba5ee05982a381eed697ef9b435cf` (evaluation only)
- Upstream weight licences: **Apache-2.0** for the decoder, prior and depth estimator; MIT for the scorer
- Runtime: `diffusers==0.40.0` + `transformers==5.20.2` + `peft==0.21.0` + `torch==2.14.0` — every loaded weight file
  is safetensors, **nothing is unpickled and no Hub-hosted code is executed**
- Repository adaptation: **E2E** (bounded LoRA fine-tuning of the UNet attention projections on captioned images whose
  depth hints come from the pinned estimator, with a portable safetensors adapter)

## Two things to know before you start

**The hint decides the layout, the prompt decides the content.** `compute_hints()` runs DPT on each 512² centre crop
and min-max normalises the relative depth to 0..255; `generate(prompts, hints)` takes one hint per prompt. The tutorial's
Section 7 changes only the hint (flat, mismatched or original) to show the split.

**Generation has no ground truth, and the numbers say what they are.** `evaluate()` reports the held-out *denoising
loss* with each record's own hint, at fixed timesteps with seeded noise, so frozen and adapted models see identical
inputs. `metrics.score_generations()` reports CLIP prompt similarity, label accuracy and similarity to real
photographs, and `real_photo_reference()` the same on the real photographs, leave-one-out (each photograph compared
with the other photographs of its caption, itself excluded) — a reference line, not a ceiling: generated images can
score above it (`real_photo_baseline()` is kept as an alias). `metrics.score_depth_fidelity()`
reports the Pearson correlation and the scale/offset-aligned error between each generated image's estimated depth and
its hint, next to a mismatched-hint baseline. None of these is a human judgement of image quality.

## Quick start

```python
from kandinsky_controlnet_depth_pipeline import KandinskyDepthPipeline, fetch_sample_dataset, sample_prompts
from kandinsky_controlnet_depth_pipeline.metrics import ClipScorer, score_depth_fidelity, score_generations

pipe = KandinskyDepthPipeline.from_pretrained(use_lora=True, allow_download=True)  # verifies 3 snapshots, loads UNet + LoRA, MoVQ
splits = fetch_sample_dataset()                                    # 36 / 12 / 12 pinned CC0 iNaturalist bird photographs
records = splits["train"] + splits["validation"] + splits["test"]
pipe.compute_hints(records)                                        # DPT depth hints, cached by pixel digest
pipe.encode_prompts(sample_prompts(records)); pipe.release_prior()
print(pipe.evaluate(splits["test"])["denoising_mse"])              # frozen model, held-out, hint-conditioned
test = splits["test"]
images = pipe.generate([r["caption"] for r in test], [pipe.depth_hint(r) for r in test], seed=1000)["images"]
print(score_generations(ClipScorer(allow_download=True), images, references=test), score_depth_fidelity(pipe, images))
pipe.adapt(splits["train"], splits["validation"])                 # bounded LoRA fine-tuning, epoch kept by validation loss
pipe.save_artifact("outputs/adapter")
```

## Weights layout

```
weights/kandinsky-2-2-controlnet-depth/  README.md  model_index.json  scheduler/  movq/  unet/  dimer-base-manifest.json
                                         unet/diffusion_pytorch_model.safetensors  (git-ignored, 5.01 GB)
                                         movq/diffusion_pytorch_model.safetensors  (git-ignored, 271 MB)
weights/kandinsky-2-2-prior/             configs, tokenizer, dimer-base-manifest.json  (safetensors git-ignored, 10.57 GB)
weights/dpt-large/                       README.md  config.json  preprocessor_config.json  dimer-base-manifest.json
                                         model.safetensors  (git-ignored, 1.37 GB)
weights/clip-vit-b-32-laion2b/           config, tokenizer and preprocessor files  dimer-base-manifest.json  (605 MB model git-ignored)
weights/inat-birds/                      the 60 pinned photographs, cached on first fetch (git-ignored)
```

`from_pretrained()` calls `stage_missing_files()`, `stage_missing_prior_files()` and `stage_missing_depth_files()`
(fetch only absent manifest entries, only at the pinned 40-character commits, with `allow_download=True`), then
`verify_snapshot()`, `verify_prior_snapshot()` and `verify_depth_snapshot()` (byte size + SHA-256 of every entry).
`docs/WEIGHTS.md` records the provenance of all four snapshots, including the conversion pull request.

## Sample data

`fetch_sample_dataset()` fetches 60 research-grade iNaturalist photographs of six North American birds (10 per species,
CC0 1.0) from the public open-data bucket, each pinned by byte size and SHA-256 in `SAMPLE_RECORDS`. Captions come from
one template per species. `build_sample_dataset` draws a seeded 6 / 2 / 2 stratified split per species (36 / 12 / 12)
and `check_split_disjoint` asserts no image appears twice. `write_dataset_csv` / `load_byod_dataset` support BYOD.

## Adapter artifacts

`save_artifact(dir)` writes `adapter.safetensors` (the 176 LoRA tensors — rank 8 on `to_q`, `to_k`, `to_v`, `to_out.0`,
1,646,592 parameters) and `manifest.json` with the decoder, prior and depth-estimator identities, the LoRA
configuration, the training configuration and history, and the file digest.
`KandinskyDepthPipeline.from_artifact(dir)` re-verifies the snapshots and checks the format, base model, estimator,
tensor scope and digest before deserialising.

## Conversion check

`python tools/verify_conversion.py` downloads `main`'s `.bin` files and the pinned safetensors at their exact commits,
verifies their SHA-256, and compares every tensor (keys, shapes, dtypes, `torch.equal`). It needs `torch`,
`safetensors` and `huggingface-hub`, about 11 GB of disk and no GPU. Its 2026-09-29 run on a Kaggle CPU kernel
found both components bit-identical; the record is in `docs/release-verification.md`.

## Tests

```
pip install -e . --no-deps
pytest
```

The core suite runs offline with only `numpy` and `pillow`: temporary manifests, synthetic images and a stub UNet.
`tests/test_adaptation.py` and `tests/test_diffusers_path.py` also exercise `torch`, `diffusers` and `peft` on tiny
random models when those libraries are installed, and are skipped otherwise. `tests/test_tutorial_stages.py` executes
the generated notebook's carrier and `run_stage` code (always), and runs every tutorial stage on CPU against stubs when
`torch` is installed.

## Tutorial

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kurtvalcorza/kandinsky-controlnet-depth-pipeline/blob/main/tutorials/kandinsky_controlnet_depth_colab.ipynb)

`tutorials/kandinsky_controlnet_depth_colab.ipynb` is declared `E2E` in `GUIDED` mode and is **standalone** (DIMER
Notebook Specification 2.2 §4): it is generated by `tools/build_notebook.py` from `tools/notebook_template.py` and
carries, byte for byte and SHA-256-verified, the package's four modules, the stage runner `tools/tutorial_stages.py`,
the hash-locked requirements `tutorials/requirements-colab.lock.txt`, the four snapshot manifests and the licence. It
carries the §3.5 guided layer (how-to-use, roadmap, glossary, predictions, check-your-reasoning answers, a
change-one-thing activity, troubleshooting and a conclusion scaffold).

The notebook installs nothing into its own kernel. It downloads a pinned `uv` wheel (checked by size and SHA-256),
builds an isolated CPython 3.12.12 environment, and installs the lock into it with `--require-hashes --only-binary
:all:`; each stage (`weights`, `prepare`, `encode`, `frozen`, `activity`, `adapt`, `evaluate`, `reload`) then runs in its
own process and hands results to the next only through files. A hosted runtime's preloaded packages are never
replaced, so `Run all` needs no restart. The lock is compiled from the `pyproject.toml` pins for Colab and Kaggle
(`uv pip compile pyproject.toml --python-version 3.12 --python-platform x86_64-manylinux_2_28 --generate-hashes
--index-url https://pypi.org/simple --only-binary :all: -o tutorials/requirements-colab.lock.txt`); recompile it and
regenerate the notebook whenever a pin changes.

## Release status

**Candidate** — the current blob is `fecba48d` (branch `deps/transformers-5.20.2` at `1c1da6b`, unpushed; the transformers 5.20.2 / huggingface-hub 1.32.0 lock; not yet on `main`): it differs from `main`'s blob `f15290e5` (`1270224`, the filelock 4.3.3 regeneration of PR #9) only in the carried lock's `transformers` pin (5.17.0 → 5.20.2) with its hashes, the lock and source digests, and the carried source revision (`fa11fa4` → `b99aa3b`). Its default path passed on a hosted Colab Tesla T4 on 2026-12-08 (Colab CLI 0.8.0 `colab exec -f`, not a browser `Run all`; 11/11 code cells, exit 0, 0 errors, 1461.2 s): every frozen-model figure and reload parity equal the 2026-11-02 run of `be42e738`, and the adapted-model figures differ from it as they did between earlier hosted runs. No DAT20 refusal run was made of `fecba48d`, and no hosted run of `f15290e5` was made. The hosted runs of `be42e738` and of earlier blobs are history for it (REL14). REL12 (an accepted hosted BYOD input) and REL2 (a browser `Run all`) stay open for this blob.

History (REL14): the blob `be42e738` (the current blob on 2026-11-02, `main` at `43415c8`, after the 2026-11 lock upgrades) shows a refused BYOD input as exactly one `Refused: <file>: <reason>` line, with no traceback, and stops Run all at that cell. Its default path (2026-11-02; 11 code cells, exit 0, 0 errors) and its scripted DAT20 refusal (2026-11-02; `USE_BYOD=True;BYOD_PATH=/etc`: exactly one `Refused:` line at cell `kandinsky_controlnet_depth-15`, no traceback, earlier cells clean, VM released) both passed on a hosted Colab Tesla T4 (Colab CLI `colab exec -f`, not a browser `Run all`), and the hosted runs of earlier blobs, including `9746674c`, are history for it (REL14). REL12 (a hosted BYOD run) and REL2 (a browser `Run all`) stay open for this blob, as does every other open gate recorded in `docs/release-verification.md`.

History (REL14): The blob `9746674c` (the current blob on 2026-10-26; history since the 2026-11 lock upgrades; code commit `98a80b1`) shows a refused BYOD input as one `Refused: <file>: <reason>` line with no traceback and removes the earlier run's results (NOTEBOOK_SPEC 3.0 DAT19/DAT20); passed on a hosted Colab T4 on 2026-10-26: its default path (11/11 code cells, one pass, no restart, 0 errors) and its scripted DAT20 refusal (`USE_BYOD=True;BYOD_PATH=/etc`: one `Refused:` line, no traceback). Remaining gates: REL12 (an accepted hosted BYOD input) and REL2 (a browser `Run all`). The runs of blob `373f1ec4` and earlier are history (REL14). the tutorial notebook was regenerated after the 2026-10-02 notebook review (explanations, the
leave-one-out real-photo reference and small printed outputs changed), so the hosted records belong to its
previous revision; revision `b9d2829` has one recorded Colab CLI run on a fresh T4 (2026-10-04, default path, one pass, no
restart), history under REL14. The previous revision runs in an isolated hash-locked environment and passed `Run all` in one pass on Google
Colab and on a strict Kaggle T4 run, plus the REL12 BYOD journey, at `c86e3fe`; the conversion check proved the pinned
safetensors bit-identical to `main`. A strict clean-executor run and the BYOD journey at the then-current revision were needed before
it could be promoted again. See `docs/release-verification.md` and `STATUS.md`.

## Licensing

- Upstream weights: Apache-2.0 (`kandinsky-community/kandinsky-2-2-controlnet-depth`, `kandinsky-community/kandinsky-2-2-prior`, `Intel/dpt-large`); the scorer is MIT.
- Tutorial data: iNaturalist research-grade photographs, each CC0 1.0 (observers credited in `samples.py`).
- This repository's code and documentation: Apache-2.0 (`LICENSE`).

## AI Assistance Disclosure

This repository’s code and accompanying documentation were developed with generative AI assistance for code development and technical writing under maintainer direction. The maintainer remains responsible for reviewing the implementation, validating results, and making release decisions. AI assistance does not constitute independent verification, provider endorsement, or release approval.
