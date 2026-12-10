# FFT · LoRA · DoRA 감성 분류 비교 (과제 범위 밖 추가 실험)

Day 8의 NSMC 감성 분류에서 **전체 미세 튜닝(FFT)**, **LoRA**, **DoRA**를 같은 조건으로 비교했습니다. 과제의 TODO가 아니며, 스크립트와 이 문서는 AI(Claude)의 도움으로 작성했습니다(REPORT 6절에 기록 필요).

처음 질문은 "왜 FFT가 LoRA·DoRA보다 높게 나오는가"였고, 대조군을 추가하며 답을 좁혔습니다. 숫자는 모두 seed 3개 평균±표준편차(%)입니다.

## 요약

1. **LoRA ≈ DoRA.** 네 조건(임베딩 유무 × Light·Basic) 모두 차이가 0.5%p 이하로 표준편차 안입니다. DoRA는 약 1.5배 느립니다.
2. **FFT가 앞선 이유는 임베딩 학습입니다.** FFT에서 임베딩만 고정하면 LoRA 수준으로 떨어지고(−5~9%p), LoRA에 임베딩을 열어 주면 FFT를 넘습니다(+7~8%p). "저랭크라서 표현력이 모자란다"는 설명은 맞지 않았습니다.
3. **LoRA+임베딩이 FFT보다 높은 것은 대부분 FFT의 lr 설정 때문입니다.** 몸통 lr만 낮추면 Basic에서 FFT가 LoRA+임베딩과 같아집니다. Light는 1.2~1.6%p 차이가 남지만 표준편차(0.8) 수준이라 확정하지 못합니다.
4. **LoRA의 실익은 정확도가 아니라 비용입니다.** 학습 파라미터가 FFT의 약 30%(Light 173k 대 532k, Basic 712k 대 2.38M)이고, lr 하나로도 바로 잘 됩니다.

## 실험 조건

| 항목 | 값 |
| --- | --- |
| backbone | 노트북의 Light(2층, emb 128, 약 66만 파라미터)와 Basic(4층, emb 192, 약 295만 파라미터) 사전 학습 checkpoint |
| 데이터 | NSMC. train 4,000개, val 800개(전체), test 앞 2,000개 |
| 학습 | batch 16, 3 epoch, AdamW(weight decay 0.1), 마지막 non-pad 위치의 logits |
| 비교 공정성 | 같은 checkpoint, 같은 head 초기화(`set_seed` 뒤에 head 생성), 같은 seed(0, 1, 2) |
| lr | 3e-4, 1e-3, 3e-3 중 val 평균이 가장 높은 값 |
| LoRA·DoRA | peft 0.22.0, r=8, alpha=16, dropout 0. attention의 Q·K·V·out_proj와 FFN 두 Linear에 적용, 새 head 학습 |
| 장비 | Apple MPS (시간 측정은 다른 작업과 겹쳐 흔들림) |

Basic backbone은 `experiments/pretrain_basic.py`로 만들었습니다(2 epoch, loss 8.16 → 6.74, 생성 문장은 반복적). 노트북의 `RUN_BASIC` 셀과 같은 설정입니다.

방식 이름은 다음과 같습니다.

| 이름 | 학습하는 것 |
| --- | --- |
| `fft` | 모든 파라미터. head만 2 class로 교체 |
| `fft_noemb` | fft에서 token·position 임베딩만 고정 |
| `fft_split` | fft인데 몸통(블록·final_norm)의 lr만 `lr × 비율`로 낮춤. 임베딩과 head는 `lr` |
| `partial` | Day 8 방식. 마지막 블록 + final_norm + 새 head |
| `lora` / `dora` | 어댑터 + 새 head. 임베딩은 고정 |
| `lora_emb` / `dora_emb` | 위에 token·position 임베딩 전체 학습 추가 |

## 결과 1: 기본 비교

lr은 val 기준 최적값입니다. 학습 파라미터 비율은 같은 규모의 FFT 대비입니다.

**Light**

| 방식 | 학습 파라미터 | lr | train | val | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFT | 532,482 (100%) | 1e-3 | 84.7±3.5 | 66.0±1.8 | 66.8±1.8 |
| Partial (Day 8) | 198,402 (37%) | 1e-3 | 77.3±0.6 | 61.4±1.0 | 62.1±0.6 |
| LoRA | 37,122 (7.0%) | 1e-3 | 70.4±0.9 | 61.8±0.4 | 62.8±0.9 |
| DoRA | 39,426 (7.4%) | 1e-3 | 70.1±1.2 | 61.9±0.4 | 62.9±0.9 |

**Basic**

| 방식 | 학습 파라미터 | lr | train | val | test |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFT | 2,378,498 (100%) | 1e-3 | 86.7 | 67.8 (n=6) | 68.1 (n=6) |
| Partial (Day 8) | 445,058 (19%) | 3e-4 | 72.5±0.8 | 61.6±1.5 | 62.7±2.0 |
| LoRA | 110,978 (4.7%) | 1e-3 | 72.1±2.1 | 61.9±0.5 | 61.9±0.1 |
| DoRA | 117,890 (5.0%) | 1e-3 | 72.4±2.4 | 62.4±0.2 | 62.2±0.5 |

Basic FFT는 같은 seed로 두 번 돌렸는데 값이 달랐습니다(val 68.4±1.0 → 67.1±2.8). 그래서 6개 run 평균을 적었습니다. 원인은 모릅니다. Light는 두 번 모두 소수점까지 같았고, 임베딩을 학습하는 `lora_emb`도 Basic에서 똑같이 재현됐습니다.

시간은 Light에서 FFT 6초, LoRA 9초, DoRA 13초, Basic에서 FFT 33초, LoRA 34초, DoRA 51초였습니다. 이 크기에서는 LoRA가 FFT보다 빠르지 않습니다.

## 결과 2: 임베딩 대조 (lr 1e-3)

| 방식 | Light 파라미터 | Light val | Light test | Basic 파라미터 | Basic val | Basic test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FFT | 532,482 | 66.0±1.8 | 66.8±1.8 | 2,378,498 | 67.8 (n=6) | 68.1 (n=6) |
| FFT, 임베딩 고정 | 396,290 | 61.1±0.6 | 61.7±0.1 | 1,777,922 | 58.7±1.5 | 59.2±1.0 |
| LoRA | 37,122 | 61.8±0.4 | 62.8±0.9 | 110,978 | 61.9±0.5 | 61.9±0.1 |
| LoRA + 임베딩 | 173,314 | 68.9±0.2 | 69.5±0.4 | 711,554 | 69.6±1.6 | 69.9±1.0 |
| DoRA + 임베딩 | 175,618 | 69.1±0.2 | 69.3±0.7 | 718,466 | 69.8±2.0 | 69.8±1.1 |

- FFT에서 임베딩을 고정하면 Light는 5.0%p, Basic은 9.1%p 떨어져 LoRA와 비슷해집니다.
- LoRA에 임베딩을 열면 Light는 +7.1%p, Basic은 +7.7%p 오릅니다.
- 임베딩을 고정한 FFT와 비교하면 LoRA는 Light에서 같은 수준(61.8 대 61.1), Basic에서는 오히려 3.2%p 높습니다(61.9 대 58.7). 어댑터가 몸통 학습을 충분히 대신하고, 모자란 것은 임베딩 쪽이었습니다.

## 결과 3: FFT에서 lr 나누기 (lr 1e-3)

`fft_split`은 임베딩과 head에는 lr 1e-3을 주고, 몸통에는 비율을 곱한 lr을 줍니다. 임베딩이 높은 lr을 원할 것이라는 추측으로 만들었고, 비율은 두 값만 시도했습니다.

| 방식 | Light val | Light test | Basic val | Basic test |
| --- | ---: | ---: | ---: | ---: |
| FFT (lr 하나) | 66.0±1.8 | 66.8±1.8 | 67.8 (n=6) | 68.1 (n=6) |
| FFT, 몸통 0.1배 | 65.5±0.4 | 65.8±0.5 | 69.6±1.6 | 69.9±0.8 |
| FFT, 몸통 0.3배 | 67.3±0.8 | 68.3±0.8 | **70.0±1.6** | **70.5±0.7** |
| LoRA + 임베딩 | 68.9±0.2 | 69.5±0.4 | 69.6±1.6 | 69.9±1.0 |
| DoRA + 임베딩 | 69.1±0.2 | 69.3±0.7 | 69.8±2.0 | 69.8±1.1 |

- Basic: lr만 나눠도 FFT가 67.8에서 70.0으로 올라 LoRA+임베딩과 같아졌습니다.
- Light: 66.0에서 67.3으로 올랐지만 LoRA+임베딩(68.9)과 1.2~1.6%p 차이가 남습니다.
- 과적합 가설("전체를 풀면 외운다")은 근거가 약합니다. 튜닝한 FFT의 train·val 격차(Basic 86.1 대 70.0)가 LoRA+임베딩(85.1 대 69.6)과 비슷합니다.

## 한계

- backbone이 덜 학습됐습니다(Basic도 사전 학습 loss 6.7). 잘 학습된 큰 모델에서는 임베딩을 보통 고정하므로 같은 결론이 나온다는 보장이 없습니다.
- lr 격자가 3개로 성기고 seed가 3개입니다. lr을 val로 골랐으니 val은 낙관적이고 test가 더 믿을 만합니다.
- `lora_emb`는 lr 3e-3을, `dora_emb`·`fft_noemb`·`fft_split`은 1e-3 밖의 lr을 시도하지 않았습니다. rank, alpha, 적용 위치는 바꿔 보지 않았습니다.
- Basic FFT가 재현되지 않은 원인을 못 찾았습니다.
- 시간은 MPS에서 다른 작업과 겹쳐 흔들렸습니다. 상대적인 크기만 참고하세요.

## `ym/dev`의 PEFT 실험과 비교

같은 질문을 다룬 실험입니다(`ym/day9-peft`, PR #69로 `ym/dev`에 머지, 결과는 `README.md`와 `experiments/results/`). 직접 구현한 `LoRALinear`·`DoRALinear`를 쓰고 Light·Basic을 CPU에서 돌렸습니다(seed 123~125). 조건이 달라 숫자를 바로 빼면 안 됩니다.

| 항목 | YM | 이 문서 |
| --- | --- | --- |
| 어댑터 | 직접 구현, r=4, alpha=8 | peft, r=8, alpha=16 |
| 적용 위치 | 각 블록의 `W_query`, `W_value`만 | attention 4개 + FFN 2개 |
| 어댑터 학습 파라미터 | Light 4,610(LoRA)·5,122(DoRA), Basic 13,058·14,594 | Light 37,122·39,426, Basic 110,978·117,890 |
| lr | 5e-4 하나 | 3개 중 val 최적 |
| 임베딩 | 고정 | 고정과 학습을 둘 다 비교 |
| test | 앞 800개 | 앞 2,000개 |

YM의 README 표머리 "정확도"는 val입니다. 아래는 val / test(%)입니다.

| 방식 | Light YM | Light 이 문서 | Basic YM | Basic 이 문서 |
| --- | ---: | ---: | ---: | ---: |
| Day 8 방식 | 61.7 / 62.4 | 61.4 / 62.1 | 60.7 / 62.1 | 61.6 / 62.7 |
| FFT | 64.0 / 66.3 | 66.0 / 66.8 | 65.0 / 66.4 | 67.8 / 68.1 |
| LoRA | 58.6 / 59.4 | 61.8 / 62.8 | 59.3 / 60.6 | 61.9 / 61.9 |
| DoRA | 58.2 / 58.5 | 61.9 / 62.9 | 59.0 / 60.3 | 62.4 / 62.2 |

- **같은 조건은 재현됩니다.** 학습 파라미터가 같은 Day 8 방식은 네 칸 모두 1%p 안쪽입니다.
- **LoRA ≈ DoRA, 둘 다 FFT보다 낮다**는 방향도 같습니다. LoRA와 FFT의 val 차이는 Light에서 YM −5.4 대 −4.3, Basic에서 −5.7 대 −5.9로 비슷합니다.
- **낮은 이유는 위의 임베딩 대조로 설명됩니다.** 두 실험 모두 어댑터가 임베딩을 못 건드립니다. YM의 Rank 1~8 실험(Light, LoRA 57.2·56.9·58.6·58.4)이 rank를 8배 키워도 정체한 것도 이와 맞습니다. 다만 이 문서에서는 rank를 바꿔 보지 않았으니 "맞는다"까지만 말할 수 있습니다.
- **Partial과 LoRA의 순서는 다릅니다.** YM은 Basic에서 Partial이 1.3%p 높고(val 60.67 대 59.33), 이 문서는 LoRA가 0.2%p 높아 사실상 같습니다(61.87 대 61.64). 어댑터가 작고(q·v만, r=4) lr을 맞추지 않은 영향일 수 있지만 분리해 보지 않았습니다. YM의 결론("비용을 줄이려면 어댑터보다 학습 범위를 좁히는 쪽이 낫다")은 그 설정에서의 결과로 읽어야 합니다.
- **이 문서에 없는 측정이 YM에 있습니다.** Basic의 peak 메모리(Full 318MiB, LoRA 251MiB로 −21%, Day 8 방식 91MiB)와 step 시간입니다. 메모리 대부분이 activation(270MiB, 85%)이라 어댑터로 줄어드는 폭이 작다는 설명도 YM 쪽 측정입니다. peak 시점 스냅샷이라 gradient는 0.6MiB로만 잡히며, 이론값(gradient 9.1 + Adam 18.1MiB)과는 다릅니다.

## 다시 돌리기

peft는 `requirements.txt`에 없습니다. 팀 공용 파일이라 고치지 않았습니다.

```bash
pip install peft
python experiments/pretrain_basic.py        # Basic checkpoint (data/basic_ckpt.pth), 약 22분
python experiments/compare_finetune.py --scale light --seeds 0 1 2 --lrs 3e-4 1e-3 3e-3 --out data/compare.json
python experiments/compare_finetune.py --scale light --methods fft fft_noemb lora lora_emb dora_emb --lrs 1e-3
python experiments/compare_finetune.py --scale light --methods fft_split --lrs 1e-3 --body-ratio 0.3
```

`--scale basic`으로 Basic을 돌립니다. 이 문서의 원본 출력은 `experiments/logs/`에 있습니다.
