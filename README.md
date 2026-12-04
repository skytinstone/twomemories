![IEEE TCSVT submission: Locating Visual Information in Hybrid Linear-Attention Vision-Language Models](docs/figures/banner.svg)

**English** | [한국어](README.ko.md)

# Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache

**Code and per-sample results for an IEEE TCSVT submission (public, under review)**

> The repository name `twomemories` comes from the working title ("The Image Lives in Two Memories"); the submitted
> title is the one above (see "History"). Every table and figure in the paper can be regenerated from `results/`
> without a GPU.

## Dashboard: IEEE TCSVT progress

A journal has no fixed review deadlines; dates are filled in as the submission status changes. Source: ScholarOne
author dashboard (checked 2026-12-04).

| Done | Item | Date | Notes |
|:---:|---|---|---|
| ✅ | **Manuscript submitted** | **2026-11-30** | Regular Paper, manuscript ID **TCSVT-33468-2026** |
| ✅ | arXiv preprint submitted | 2026-11 | same title; awaiting moderation, identifier to follow |
| ✅ | Code and results released | 2026-12-04 | release [`tcsvt-submission`](https://github.com/skytinstone/twomemories/releases/tag/tcsvt-submission) |
| ⬜ | arXiv announcement | not announced | README and citation updated with the identifier |
| ⬜ | Editor screening, Associate Editor assigned | not announced | |
| ⬜ | Reviewers invited | not announced | |
| ⬜ | **First decision** | not announced | |
| ⬜ | Revision and response to reviewers | if requested | |
| ⬜ | **Final decision** | not announced | |
| ⬜ | Publication (IEEE Early Access) | not announced | |

✅ done · ⬜ open (updated as we go)

Length: 11 pages (IEEEtran journal, two columns) and a 3-page supplement. The manuscript carries the author's name.

## What this is about

Hybrid vision-language models such as Qwen3.5 interleave Gated DeltaNet (GDN) layers with softmax attention, so an
image is read into **two memories: the key-value rows of the visual tokens in the attention layers, and a fixed-size
recurrent state in the GDN layers.** Visual-token pruning and multimodal cache compression assume that the image lives
in the first. We test where it actually lives.

<p align="center"><img src="docs/figures/overview.png" width="620" alt="Qwen3.5 as a hybrid VLM, its KV cache and recurrent state, and the two-stage prefill with one intervention after the image"></p>

**Figure 1 of the paper.** Left: the decoder stack (pre-norm layers; six groups of three Gated DeltaNet layers and one
gated attention layer for 0.8B, eight for 4B); visual tokens from the vision encoder replace placeholder tokens at the
input embedding (early fusion). Right: the recurrent state of each GDN layer (fixed size, updated by every token) and the
KV cache of each attention layer (one row per token, visual rows in orange). Right after the last image token (*e*) one
memory is altered once, by *f* on the visual KV rows or by *g* on the state (red), and the question and the answer then
read the altered memory.

- **Protocol (two-stage prefill).** The prompt is read in two stages: the prefix and the image, then the question.
  Right after the last image token we alter **exactly one memory, once**: zero it, quantize it, replace it by matched
  noise, or remove visual tokens. The question and the answer then read the altered memory.
- **Measure (accuracy retained).** The share of the image's accuracy gain that survives, at dataset level:

  ```math
  \mathcal{R} = \frac{\mathrm{acc}_{\text{cond}} - \mathrm{acc}_{\text{blind}}}{\mathrm{acc}_{\text{full}} - \mathrm{acc}_{\text{blind}}}
  ```

  $`1`$ means the altered memory still supplies everything the image contributed, $`0`$ means nothing is left.
  Intervals are paired bootstrap 95% CIs (2,000 resamples). The same ratio of the teacher-forced loss of the reference
  answer is reported alongside.
- **Setting.** Qwen3.5-0.8B on full subsets (Apple-silicon laptop), checked on Qwen3.5-4B (100 samples per task, A100).
  Tasks: DocVQA, ChartQA, TextVQA (reading) and POPE (object presence). Quantization uses
  [hybridquant](https://github.com/skytinstone/hybridquant) unchanged (storage-time fake quantization).

## Claims and status

| # | Claim | Evidence (accuracy retained) | Status |
|---|---|---|---|
| C1 | Reading tasks get the image from the **visual KV rows**, not the recurrent state | without the visual KV rows at most **7%** remains on DocVQA, ChartQA, TextVQA (53% on POPE) | ✔ supported (0.8B) |
| C2 | There are **three carriers**: the GDN **convolution cache** also passes on the image | state zeroed **66–97%**; state and conv cache zeroed **33–69%**; all three removed **≈ 0** | ✔ supported (0.8B) |
| C3 | Both memories tolerate **low precision** after reading | 4-bit KV + 6-bit state keeps **96–101%** at a ~5× smaller simulated cache | ✔ supported (0.8B) |
| C4 | At equal KV cost, **quantize every visual token** rather than keep fewer tokens | +**50–70 points** on reading tasks; a quarter of the tokens at 16 bits keeps ≤ 48% | ✔ supported (0.8B) |
| C5 | A loss-based ratio can **invert** when the answer's form changes (letter case) | shown on POPE, so accuracy is the primary measure | ✔ supported (0.8B) |
| C6 | The split holds at **4B** and is sharper | without visual KV rows 5–6% on reading tasks; state zeroed keeps the full gain | ✔ checked (4B, 100 samples) |

**Why this method.** Training-free (the released model is used as is) · one memory altered once, so each memory's role
is isolated · dataset-level ratio with paired bootstrap intervals · tells token pruning and cache compression which
cache can be compressed in hybrid VLMs · every per-sample result is released and the 0.8B study runs on a laptop.

## Key results

The tables are generated from `results/` by `analysis/make_tables.py` (no hand-copied numbers); full tables with CIs are
in [`paper/tables/`](paper/tables).

### Accuracy retained after one intervention right after the image (Qwen3.5-0.8B, full subsets)

| Intervention | DocVQA | ChartQA | TextVQA | POPE |
|---|---|---|---|---|
| visual KV rows removed (state kept) | 0.02 | 0.03 | 0.07 | 0.54 |
| recurrent state zeroed (conv cache kept) | 0.97 | 0.66 | 0.93 | 0.91 |
| recurrent state and conv cache zeroed | 0.69 | 0.33 | 0.69 | 0.48 |
| KV rows, state and conv cache removed | −0.01 | −0.01 | −0.01 | −0.02 |
| 4-bit KV + 6-bit state | 1.00 | 0.96 | 1.00 | 0.99 |

- Subsets: DocVQA val 200, ChartQA test 200, TextVQA val 200, POPE test 300 (fixed ids in `configs/subsets/`)
- Qwen3.5-4B check (100 samples per task): `paper/tables/table_4b_vs_08b.tex`

### Figures

**Accuracy and loss retained per condition.** Filled: accuracy retained; open: loss retained, with 95% paired
bootstrap intervals. 1: the altered cache supplies the image's full gain; 0 (dashed): none of it.

![retained per condition](paper/figures/retained_Qwen3.5-0.8B.png)

**Removing the carriers of the image.** "Zero" keeps the zeroed KV rows in the softmax; "drop" removes them. "State
zero" leaves the convolution cache, which still holds the last three visual tokens; 0_C clears it too.

![carriers](paper/figures/fig_channels.png)

**Bits versus tokens at equal cost.** Accuracy retained against the bits the image's KV rows cost per element and
original visual token. Each line deletes visual tokens uniformly (κ = 1, 0.5, 0.25) at a fixed KV bit-width.

![tokens vs bits](paper/figures/fig_tokens_bits.png)

**Loss versus accuracy.** One point per condition and task; dashed: equality.

![loss vs accuracy](paper/figures/fig_case.png)

## Next

| Item | Planned |
|---|---|
| Add the arXiv identifier to this README, `CITATION.cff` and the BibTeX entry | when the preprint is announced |
| Respond to the editor and reviewers | when the first decision arrives |
| Update the dashboard (Associate Editor, reviewers, decisions) | as the status changes |

## Layout

```
src/twomem/     model loading, two-stage prefill, interventions (quant), token deletion,
                cache-size accounting (budget), data loaders, metrics and paired bootstrap, cell runner
configs/        phase configs (phase1_probe, phase2_bits, phase3_tokens, phase5_channels, core4b), fixed subsets
scripts/        run_phase.py / run_cell.py, checks (check_l1, check_l2, check_twostage), Colab helpers
analysis/       make_tables.py, figures.py, paper_figures.py, report.py
results/        *.jsonl, one line per sample: mac/ (0.8B, paper), colab/ (4B, paper), checks/;
                local/ is a 5-sample path check, not used in the paper
paper/          LaTeX sources, figures, tables
docs/           assumptions.md, decision_log.md (D-entries), experiment_log.md, colab_runbook.md (Korean)
```

## Running

Install (Python ≥ 3.10; results were produced with hybridquant commit `405a86a`, recorded in every result line):

```
git clone https://github.com/skytinstone/twomemories.git && cd twomemories
python -m venv .venv && source .venv/bin/activate
pip install "hybridquant @ git+https://github.com/skytinstone/hybridquant.git@405a86a"
pip install -e ".[analysis,dev]"
pytest -q                                   # CPU smoke tests on a tiny random model
```

Regenerate the paper's tables and figures (no GPU):

```
python analysis/make_tables.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/tables/Qwen3.5-0.8B
python analysis/make_tables.py --model Qwen/Qwen3.5-4B   --results results/colab --out paper/tables/Qwen3.5-4B
python analysis/figures.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/figures/retained_Qwen3.5-0.8B.pdf
python analysis/paper_figures.py --allow-local
python scripts/check_twostage.py            # two-stage vs single-pass prefill
```

Re-run an experiment (resumes from existing result lines; models and data come from the Hugging Face Hub):

```
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine --dry-run
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine
```

Colab (A100, 4B check): see [`docs/colab_runbook.md`](docs/colab_runbook.md).

## History

The project started on 2026-11-07 with the working title "The Image Lives in Two Memories" and a plan to run every phase
on Qwen3.5-4B in Colab. The first main run (`results/v0.2-main`) used chat templates that default to thinking mode and
was discarded (D-29). The main experiment then moved to Qwen3.5-0.8B on full subsets on the laptop (D-30), with
accuracy retained as the primary measure (D-31) and a 100-sample check on 4B (D-33). Clean-removal conditions (KV
drop, state + conv cache zero; phase 5, D-27) separated the convolution cache as a third carrier. The title went from
the question form "Where Does the Image Live?" (D-34) to the technical title above, and the repository was made public
for the preprint (D-35). Decisions are logged in [`docs/decision_log.md`](docs/decision_log.md) (Korean).

## Citation

```bibtex
@misc{shin2026locating,
  title  = {Locating Visual Information in Hybrid Linear-Attention Vision-Language Models:
            Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache},
  author = {Shin, Minseok},
  year   = {2026},
  note   = {Manuscript under review at IEEE Transactions on Circuits and Systems for Video Technology},
  url    = {https://github.com/skytinstone/twomemories}
}
```

## License

Code: MIT. The datasets (DocVQA, ChartQA, TextVQA, POPE) and Qwen3.5 weights are under their own licenses; see
`docs/assumptions.md`.
