# Locating Visual Information in Hybrid Linear-Attention Vision-Language Models

**Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache**

Minseok Shin (Horcrux Technologies)

**Language:** English (below) · 한국어는 아래 "한국어" 항목을 펼치세요.

<details open>
<summary><b>English</b></summary>

Code, configurations, subset ids and raw per-sample results for the manuscript (under review at IEEE Transactions on
Circuits and Systems for Video Technology). Every table and figure in the paper can be regenerated from the
`results/` files in this repository without a GPU.

## Summary

Hybrid VLMs such as Qwen3.5 interleave Gated DeltaNet (GDN) layers with softmax attention, so an image is read into
two memories: the key-value rows of the visual tokens in the attention layers, and a fixed-size recurrent state
(plus a short convolution cache) in the GDN layers. We read the prompt in two stages, alter exactly one memory once
right after the last image token, and measure how much of the image's accuracy gain survives:

```
retained = (acc_cond − acc_blind) / (acc_full − acc_blind)      dataset-level, paired bootstrap 95% CI
```

Main findings on Qwen3.5-0.8B (full subsets; `results/mac/`):

| intervention after the image | DocVQA | ChartQA | TextVQA | POPE |
|---|---|---|---|---|
| remove visual KV rows (state kept) | 0.02 | 0.03 | 0.07 | 0.54 |
| zero recurrent state (conv cache kept) | 0.97 | 0.66 | 0.93 | 0.91 |
| zero recurrent state and conv cache | 0.69 | 0.33 | 0.69 | 0.48 |
| remove KV rows, state and conv cache | −0.01 | −0.01 | −0.01 | −0.02 |
| 4-bit KV + 6-bit state | 1.00 | 0.96 | 1.00 | 0.99 |

- Reading tasks depend on the visual KV rows; object presence (POPE) is partly carried by the state.
- The convolution cache is a third carrier of visual information.
- After reading, 4-bit KV and a 6-bit state keep the gain within the bootstrap intervals; at equal KV cost,
  quantizing every visual token beats keeping fewer tokens.
- A 100-sample check on Qwen3.5-4B (`results/colab/`) agrees.

Confidence intervals and all other conditions are in [`paper/tables/`](paper/tables).

## Installation

Python ≥ 3.10. Quantization and noise come from [hybridquant](https://github.com/skytinstone/hybridquant), imported
unchanged; the results were produced with hybridquant commit `405a86a` (recorded in every result line).

```bash
git clone https://github.com/skytinstone/twomemories.git && cd twomemories
python -m venv .venv && source .venv/bin/activate
pip install "hybridquant @ git+https://github.com/skytinstone/hybridquant.git@405a86a"
pip install -e ".[analysis,dev]"
pytest -q          # CPU smoke tests on a tiny random model, no download
```

## Reproducing the tables and figures (no GPU)

```bash
python analysis/make_tables.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/tables/Qwen3.5-0.8B
python analysis/make_tables.py --model Qwen/Qwen3.5-4B   --results results/colab --out paper/tables/Qwen3.5-4B
python analysis/figures.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/figures/retained_Qwen3.5-0.8B.pdf
python analysis/paper_figures.py --allow-local
python scripts/check_twostage.py    # two-stage vs single-pass prefill check (results/checks/)
```

`--allow-local` admits rows run on MPS/CPU; the 0.8B experiments ran on an Apple-silicon laptop.

## Re-running the experiments

Each phase is a config in `configs/`; the runner resumes from existing result lines.

| config | content |
|---|---|
| `phase1_probe` | one-sided ablations of KV / state (zero, noise, 4/8-bit) |
| `phase2_bits` | bit-width grid on both memories, with and without error feedback |
| `phase3_tokens` | visual-token deletion × KV bits at equal cost |
| `phase5_channels` | clean removal: KV drop, state + conv cache zero |
| `core4b` | key conditions on Qwen3.5-4B, 100 samples per task |

```bash
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine --dry-run
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine
```

Evaluation subsets (DocVQA val 200, ChartQA test 200, TextVQA val 200, POPE test 300) are fixed by sample id and
dataset revision in `configs/subsets/`. Models and datasets are downloaded from the Hugging Face Hub.

## Repository layout

```
src/twomem/     model loading, two-stage prefill, interventions (quant), token deletion,
                cache-size accounting (budget), data loaders, metrics and paired bootstrap, cell runner
configs/        phase configs and fixed evaluation subsets
scripts/        run_phase / run_cell, sanity checks (check_l1, check_l2, check_twostage), Colab helpers
analysis/       tables, figures, per-model report
results/        raw per-sample JSONL: mac/ (0.8B, paper), colab/ (4B, paper), checks/;
                local/ is a 5-sample path check and is not used in the paper
paper/          LaTeX sources, figures and tables
docs/           research log in Korean: assumptions, decision log, experiment log, Colab runbook
```

Each result line stores the git commit of this repository and of hybridquant, the condition, cache sizes, the
greedy answer, its task score and the teacher-forced loss of the reference answer.

</details>

<details>
<summary><b>한국어</b></summary>

논문의 코드, 설정, 평가 subset id, 샘플별 원시 결과를 담은 저장소입니다(IEEE Transactions on Circuits and Systems
for Video Technology 심사 중). 논문의 모든 표와 그림은 이 저장소의 `results/` 파일만으로 GPU 없이 다시 만들 수
있습니다.

## 요약

Qwen3.5 같은 하이브리드 VLM은 Gated DeltaNet(GDN) 층과 softmax attention 층을 번갈아 쌓습니다. 그래서 이미지는 두
메모리에 기록됩니다. attention 층의 시각 토큰 KV 행, 그리고 GDN 층의 고정 크기 recurrent state(와 짧은 convolution
cache)입니다. 프롬프트를 두 단계로 읽고, 마지막 이미지 토큰 직후 한 메모리만 한 번 바꾼 뒤, 이미지가 준 정확도
이득이 얼마나 남는지 잽니다.

```
retained = (acc_cond − acc_blind) / (acc_full − acc_blind)      데이터셋 수준, 대응 부트스트랩 95% CI
```

Qwen3.5-0.8B 주요 결과(전체 subset, `results/mac/`):

| 이미지 직후 개입 | DocVQA | ChartQA | TextVQA | POPE |
|---|---|---|---|---|
| 시각 KV 행 제거 (state 유지) | 0.02 | 0.03 | 0.07 | 0.54 |
| recurrent state 0 (conv cache 유지) | 0.97 | 0.66 | 0.93 | 0.91 |
| recurrent state와 conv cache 0 | 0.69 | 0.33 | 0.69 | 0.48 |
| KV 행·state·conv cache 모두 제거 | −0.01 | −0.01 | −0.01 | −0.02 |
| KV 4bit + state 6bit | 1.00 | 0.96 | 1.00 | 0.99 |

- 읽기 태스크는 시각 KV 행에 의존하고, 물체 존재 판단(POPE)은 일부를 state가 운반합니다.
- convolution cache가 시각 정보를 나르는 세 번째 통로입니다.
- 읽은 뒤에는 KV 4bit와 state 6bit로도 이득이 부트스트랩 구간 안에서 유지됩니다. 같은 KV 비용이면 토큰을 줄이는
  것보다 모든 시각 토큰을 양자화하는 편이 훨씬 낫습니다.
- Qwen3.5-4B 100샘플 확인(`results/colab/`)도 같은 결론입니다.

신뢰구간과 나머지 조건은 [`paper/tables/`](paper/tables)에 있습니다.

## 설치

Python 3.10 이상. 양자화와 노이즈는 [hybridquant](https://github.com/skytinstone/hybridquant)를 수정 없이 import해
씁니다. 결과는 hybridquant 커밋 `405a86a`로 만들었습니다(모든 결과 줄에 기록).

```bash
git clone https://github.com/skytinstone/twomemories.git && cd twomemories
python -m venv .venv && source .venv/bin/activate
pip install "hybridquant @ git+https://github.com/skytinstone/hybridquant.git@405a86a"
pip install -e ".[analysis,dev]"
pytest -q          # 작은 랜덤 모델로 CPU 스모크 테스트, 다운로드 없음
```

## 표·그림 재생성 (GPU 불필요)

```bash
python analysis/make_tables.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/tables/Qwen3.5-0.8B
python analysis/make_tables.py --model Qwen/Qwen3.5-4B   --results results/colab --out paper/tables/Qwen3.5-4B
python analysis/figures.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/figures/retained_Qwen3.5-0.8B.pdf
python analysis/paper_figures.py --allow-local
python scripts/check_twostage.py    # 두 단계 vs 단일 prefill 점검 (results/checks/)
```

`--allow-local`은 MPS/CPU에서 돌린 결과 줄을 허용합니다. 0.8B 실험은 Apple silicon 노트북에서 돌렸습니다.

## 실험 다시 돌리기

phase마다 `configs/`에 설정이 있고, 실행기는 이미 있는 결과 줄부터 이어서 돕니다.

| 설정 | 내용 |
|---|---|
| `phase1_probe` | KV / state 한쪽 개입 (zero, noise, 4/8bit) |
| `phase2_bits` | 두 메모리의 비트 폭 격자, error feedback 유무 |
| `phase3_tokens` | 같은 비용에서 시각 토큰 삭제 × KV 비트 |
| `phase5_channels` | 깨끗한 제거: KV drop, state + conv cache 0 |
| `core4b` | Qwen3.5-4B 핵심 조건, 태스크당 100샘플 |

```bash
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine --dry-run
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine
```

평가 subset(DocVQA val 200, ChartQA test 200, TextVQA val 200, POPE test 300)은 `configs/subsets/`에 샘플 id와
데이터셋 revision으로 고정돼 있습니다. 모델과 데이터는 Hugging Face Hub에서 받습니다. 4B를 Colab에서 돌린 절차는
[`docs/colab_runbook.md`](docs/colab_runbook.md)에 있습니다.

## 구조

```
src/twomem/     모델 로드, 2단 prefill, 개입(quant), 토큰 삭제, 캐시 크기 회계(budget),
                데이터 로더, 지표와 대응 부트스트랩, 셀 실행기
configs/        phase 설정과 고정 평가 subset
scripts/        run_phase / run_cell, 점검(check_l1, check_l2, check_twostage), Colab 보조
analysis/       표, 그림, 모델별 보고서
results/        샘플별 원시 JSONL: mac/(0.8B, 논문), colab/(4B, 논문), checks/;
                local/은 5샘플 경로 검증용이며 논문에 쓰지 않음
paper/          LaTeX 원고, 그림, 표
docs/           연구 기록(한국어): 전제, 결정 기록, 실험 기록, Colab 절차
```

결과 줄마다 이 저장소와 hybridquant의 커밋, 조건, 캐시 크기, greedy 답, 태스크 점수, 정답의 teacher-forced loss가
기록됩니다.

</details>

## Citation

```bibtex
@misc{shin2026locating,
  title  = {Locating Visual Information in Hybrid Linear-Attention Vision-Language Models:
            Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache},
  author = {Shin, Minseok},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/skytinstone/twomemories}
}
```

## License

Code: MIT. The datasets (DocVQA, ChartQA, TextVQA, POPE) and Qwen3.5 weights are under their own licenses; see
`docs/assumptions.md`.
