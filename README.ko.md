![IEEE TCSVT submission: Locating Visual Information in Hybrid Linear-Attention Vision-Language Models](docs/figures/banner.svg)

[English](README.md) | **한국어**

# Locating Visual Information in Hybrid Linear-Attention Vision-Language Models: Training-Free Interventions on the KV Cache, Recurrent State and Convolution Cache

**IEEE TCSVT 투고 논문의 코드와 샘플별 결과 (공개, 심사 중)**

> 레포 이름 `twomemories`는 작업 제목("The Image Lives in Two Memories")에서 왔습니다. 투고한 제목은 위와 같습니다(아래
> "이력"). 논문의 모든 표와 그림은 `results/`만으로 GPU 없이 다시 만들 수 있습니다.

## Dashboard: IEEE TCSVT 진행 현황

저널은 정해진 심사 일정이 없어서, 투고 상태가 바뀔 때마다 날짜를 채웁니다. 출처: ScholarOne 저자 대시보드
(2026-12-04 확인).

| 진행 | 항목 | 날짜 | 비고 |
|:---:|---|---|---|
| ✅ | **원고 제출** | **2026-11-30** | Regular Paper, 원고 번호 **TCSVT-33468-2026** |
| ✅ | arXiv 프리프린트 제출 | 2026-11 | 같은 제목, 검토(moderation) 대기 중, 번호는 발급 후 기재 |
| ✅ | 코드·결과 공개 | 2026-12-04 | 릴리스 [`tcsvt-submission`](https://github.com/skytinstone/twomemories/releases/tag/tcsvt-submission) |
| ⬜ | arXiv 게시 | 미정 | 번호가 나오면 README와 인용 정보 갱신 |
| ⬜ | 편집장 검토, Associate Editor 배정 | 미정 | |
| ⬜ | 리뷰어 초대 | 미정 | |
| ⬜ | **1차 결정** | 미정 | |
| ⬜ | 수정본 제출과 리뷰 답변 | 요청 시 | |
| ⬜ | **최종 결정** | 미정 | |
| ⬜ | 게재 (IEEE Early Access) | 미정 | |

✅ 완료 · ⬜ 남음 (진행에 맞춰 갱신)

분량: 본문 11쪽(IEEEtran 저널, 2단)과 보충자료 3쪽. 원고에는 저자 이름이 들어갑니다.

## 연구 개요

Qwen3.5 같은 하이브리드 VLM은 Gated DeltaNet(GDN) 층과 softmax attention 층을 번갈아 쌓습니다. 그래서 이미지는
**두 메모리, 곧 attention 층의 시각 토큰 KV 행과 GDN 층의 고정 크기 recurrent state에 기록됩니다.** 시각 토큰
pruning과 멀티모달 캐시 압축은 이미지가 앞쪽(KV)에 있다고 가정합니다. 우리는 실제로 어디에 있는지 잽니다.

<p align="center"><img src="docs/figures/overview.png" width="620" alt="하이브리드 VLM인 Qwen3.5의 구조, KV cache와 recurrent state, 이미지 직후 한 번 개입하는 2단 prefill"></p>

**논문 Figure 1.** 왼쪽: 디코더 층 구조(pre-norm 층, 0.8B는 Gated DeltaNet 3층 + gated attention 1층 묶음이 6개,
4B는 8개). 비전 인코더의 시각 토큰은 입력 임베딩에서 placeholder 토큰 자리에 들어갑니다(early fusion). 오른쪽: GDN
층마다 있는 recurrent state(고정 크기, 매 토큰 갱신)와 attention 층마다 있는 KV cache(토큰당 한 행, 시각 행은
주황색). 마지막 이미지 토큰 직후(*e*) 시각 KV 행에 *f*를, 또는 state에 *g*를 한 번 적용하고(빨간색), 그 뒤 질문과
답 생성이 바뀐 메모리를 읽습니다.

- **프로토콜 (2단 prefill).** 프롬프트를 두 단계로 읽습니다. 먼저 prefix와 이미지, 다음에 질문입니다. 마지막 이미지
  토큰 직후 **한 메모리만 한 번** 바꿉니다. 0으로 만들거나, 양자화하거나, 같은 크기의 노이즈로 바꾸거나, 시각 토큰을
  지웁니다. 그 뒤 질문과 답 생성이 바뀐 메모리를 읽습니다.
- **지표 (accuracy retained).** 이미지가 준 정확도 이득 중 남은 비율을 데이터셋 수준에서 잽니다.

  ```math
  \mathcal{R} = \frac{\mathrm{acc}_{\text{cond}} - \mathrm{acc}_{\text{blind}}}{\mathrm{acc}_{\text{full}} - \mathrm{acc}_{\text{blind}}}
  ```

  $`1`$은 바뀐 메모리가 이미지의 기여를 모두 전달한다는 뜻이고, $`0`$은 아무것도 남지 않았다는 뜻입니다. 구간은 대응
  부트스트랩 95% CI(2,000회)입니다. 정답의 teacher-forced loss로 만든 같은 비율도 함께 보고합니다.
- **설정.** Qwen3.5-0.8B를 전체 subset으로(Apple silicon 노트북), Qwen3.5-4B로 확인(태스크당 100샘플, A100).
  태스크는 DocVQA, ChartQA, TextVQA(읽기)와 POPE(물체 존재). 양자화는
  [hybridquant](https://github.com/skytinstone/hybridquant)를 수정 없이 씁니다(저장 시점 fake quantization).

## 주장과 상태

| # | 주장 | 근거 (accuracy retained) | 상태 |
|---|---|---|---|
| C1 | 읽기 태스크는 이미지를 recurrent state가 아니라 **시각 KV 행**에서 가져온다 | 시각 KV 행을 빼면 DocVQA·ChartQA·TextVQA에서 **최대 7%**만 남음(POPE 53%) | ✔ 확인 (0.8B) |
| C2 | 통로는 **셋**이다: GDN의 **convolution cache**도 이미지를 전달한다 | state만 0이면 **66–97%**, state와 conv cache를 0이면 **33–69%**, 셋 다 제거하면 **≈ 0** | ✔ 확인 (0.8B) |
| C3 | 읽은 뒤 두 메모리 모두 **저정밀도**에 강하다 | KV 4bit + state 6bit로 **96–101%** 유지, 시뮬레이션 캐시 약 5배 감소 | ✔ 확인 (0.8B) |
| C4 | 같은 KV 비용이면 토큰을 줄이기보다 **모든 시각 토큰을 양자화**하라 | 읽기 태스크에서 **50–70%p** 높음, 토큰 1/4을 16bit로 두면 최대 48% | ✔ 확인 (0.8B) |
| C5 | loss 기반 비율은 답의 형태(대소문자)가 바뀌면 **뒤집힐** 수 있다 | POPE에서 확인, 그래서 정확도를 주 지표로 씀 | ✔ 확인 (0.8B) |
| C6 | **4B**에서도 같은 분할이 성립하고 더 뚜렷하다 | 시각 KV 행 없이 읽기 태스크 5–6%, state를 0으로 해도 이득이 전부 남음 | ✔ 확인 (4B, 100샘플) |

**이 방법의 장점.** Training-free(공개 모델 그대로 사용) · 한 메모리를 한 번만 바꿔 각 메모리의 역할을 분리 ·
데이터셋 수준 비율과 대응 부트스트랩 구간 · 하이브리드 VLM에서 토큰 pruning·캐시 압축이 어느 캐시를 줄여도 되는지
알려줌 · 샘플별 결과를 모두 공개하고 0.8B 실험은 노트북에서 돎.

## 주요 결과

표는 `analysis/make_tables.py`가 `results/`에서 만듭니다(손으로 옮긴 수치 없음). CI가 포함된 전체 표는
[`paper/tables/`](paper/tables)에 있습니다.

### 이미지 직후 한 번 개입했을 때 남은 정확도 이득 (Qwen3.5-0.8B, 전체 subset)

| 개입 | DocVQA | ChartQA | TextVQA | POPE |
|---|---|---|---|---|
| 시각 KV 행 제거 (state 유지) | 0.02 | 0.03 | 0.07 | 0.54 |
| recurrent state 0 (conv cache 유지) | 0.97 | 0.66 | 0.93 | 0.91 |
| recurrent state와 conv cache 0 | 0.69 | 0.33 | 0.69 | 0.48 |
| KV 행·state·conv cache 모두 제거 | −0.01 | −0.01 | −0.01 | −0.02 |
| KV 4bit + state 6bit | 1.00 | 0.96 | 1.00 | 0.99 |

- subset: DocVQA val 200, ChartQA test 200, TextVQA val 200, POPE test 300 (`configs/subsets/`에 id 고정)
- Qwen3.5-4B 확인(태스크당 100샘플): `paper/tables/table_4b_vs_08b.tex`

### 그림

**조건별 accuracy·loss retained.** 채운 점은 accuracy retained, 빈 점은 loss retained이며 95% 대응 부트스트랩
구간을 함께 그렸습니다. 1은 바뀐 캐시가 이미지 이득을 모두 전달, 0(점선)은 전혀 전달하지 못함입니다.

![조건별 retained](paper/figures/retained_Qwen3.5-0.8B.png)

**이미지 통로 제거.** "zero"는 0이 된 KV 행이 softmax에 남고, "drop"은 행을 아예 뺍니다. "state zero"는 마지막 시각
토큰 3개를 담은 convolution cache를 남기고, 0_C는 그것까지 지웁니다.

![통로 제거](paper/figures/fig_channels.png)

**같은 비용에서 비트 대 토큰.** 이미지 KV 행이 원소·원래 시각 토큰당 쓰는 비트에 대한 accuracy retained. 선마다 KV
비트 폭을 고정하고 시각 토큰을 균일하게 지웁니다(κ = 1, 0.5, 0.25).

![토큰 대 비트](paper/figures/fig_tokens_bits.png)

**loss 대 accuracy.** 조건·태스크마다 점 하나, 점선은 같은 값.

![loss 대 accuracy](paper/figures/fig_case.png)

## 남은 일

| 항목 | 예정 |
|---|---|
| arXiv 번호를 README, `CITATION.cff`, BibTeX에 추가 | 프리프린트 게시 시 |
| 편집장·리뷰어 의견에 답변 | 1차 결정이 오면 |
| 대시보드 갱신 (Associate Editor, 리뷰어, 결정) | 상태가 바뀔 때마다 |

## 구조

```
src/twomem/     모델 로드, 2단 prefill, 개입(quant), 토큰 삭제, 캐시 크기 회계(budget),
                데이터 로더, 지표와 대응 부트스트랩, 셀 실행기
configs/        phase 설정(phase1_probe, phase2_bits, phase3_tokens, phase5_channels, core4b), 고정 subset
scripts/        run_phase.py / run_cell.py, 점검(check_l1, check_l2, check_twostage), Colab 보조
analysis/       make_tables.py, figures.py, paper_figures.py, report.py
results/        *.jsonl, 샘플당 한 줄: mac/(0.8B, 논문), colab/(4B, 논문), checks/;
                local/은 5샘플 경로 검증용이며 논문에 쓰지 않음
paper/          LaTeX 원고, 그림, 표
docs/           assumptions.md, decision_log.md(D 항목), experiment_log.md, colab_runbook.md
```

## 실행

설치 (Python 3.10 이상. 결과는 hybridquant 커밋 `405a86a`로 만들었고 모든 결과 줄에 기록돼 있습니다):

```
git clone https://github.com/skytinstone/twomemories.git && cd twomemories
python -m venv .venv && source .venv/bin/activate
pip install "hybridquant @ git+https://github.com/skytinstone/hybridquant.git@405a86a"
pip install -e ".[analysis,dev]"
pytest -q                                   # 작은 랜덤 모델로 CPU 스모크 테스트
```

논문 표·그림 재생성 (GPU 불필요):

```
python analysis/make_tables.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/tables/Qwen3.5-0.8B
python analysis/make_tables.py --model Qwen/Qwen3.5-4B   --results results/colab --out paper/tables/Qwen3.5-4B
python analysis/figures.py --model Qwen/Qwen3.5-0.8B --results results/mac --allow-local --out paper/figures/retained_Qwen3.5-0.8B.pdf
python analysis/paper_figures.py --allow-local
python scripts/check_twostage.py            # 2단 vs 단일 prefill 점검
```

실험 다시 돌리기 (이미 있는 결과 줄부터 이어 돌고, 모델·데이터는 Hugging Face Hub에서 받습니다):

```
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine --dry-run
python scripts/run_phase.py --phase phase1_probe --model Qwen/Qwen3.5-0.8B --out results/mine
```

Colab(A100, 4B 확인): [`docs/colab_runbook.md`](docs/colab_runbook.md) 참고.

## 이력

2026-11-07 작업 제목 "The Image Lives in Two Memories"로 시작했고, 처음에는 모든 phase를 Colab에서 Qwen3.5-4B로 돌릴
계획이었습니다. 첫 본 실행(`results/v0.2-main`)은 thinking 모드가 기본인 chat template을 써서 무효로 처리했습니다
(D-29). 이후 본 실험을 노트북에서 Qwen3.5-0.8B 전체 subset으로 옮겼고(D-30), accuracy retained를 주 지표로 정했으며
(D-31), 4B는 100샘플 확인으로 돌렸습니다(D-33). 깨끗한 제거 조건(KV drop, state + conv cache 0; phase 5, D-27)으로
convolution cache를 세 번째 통로로 분리했습니다. 제목은 의문형 "Where Does the Image Live?"(D-34)를 거쳐 위의 기술형
제목이 됐고, 프리프린트에 맞춰 저장소를 공개했습니다(D-35). 결정 기록은
[`docs/decision_log.md`](docs/decision_log.md)에 있습니다.

## 인용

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

## 라이선스

코드는 MIT. 데이터셋(DocVQA, ChartQA, TextVQA, POPE)과 Qwen3.5 가중치는 각자의 라이선스를 따릅니다.
`docs/assumptions.md` 참고.
