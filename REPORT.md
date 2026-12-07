# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
| | | | |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.
대표 tensor 상태는 `python tools/selfcheck.py --day 7 --trace`로 확인할 수 있습니다.

```text
text
-> UTF-8 bytes / BPE token IDs
-> next-token Dataset (input, target)        (B, T) / (B, T)
-> tok_emb + pos_emb                         (B, T, C)
-> causal multi-head self-attention          (B, H, T, T) -> (B, T, C)
-> TransformerBlock x N                      (B, T, C)
-> final_norm -> out_head                    (B, T, V)
-> cross entropy loss / 다음 token 생성
-> out_head 교체 -> 마지막 non-pad 위치 logits (B, 2)
```

설명:

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
### 2.3 Attention (single-head, causal multi-head)
### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

- 전체 테스트 결과 (`python tools/selfcheck.py --all`): 84 passed (Day 2~8)
- 초기 loss와 `ln(vocab_size)` 비교: 5.939 vs 5.704 (Smoke config, V=300, 학습 전 무작위 batch `(4, 16)`)
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): 노트북 Day 5 셀에서 `causal_mask=True`일 때 상삼각이 모두 0이었고(`False`일 때는 미래 위치에도 가중치가 있음), 미래 token을 바꿔도 과거(0~4) 출력이 같았음 (True)
- tiny-batch overfit: 초기 loss 5.850 -> 최종 loss 0.0030 (200 step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | 140,160 | 67 | 1 epoch (5천 자, train 270 / val 55 sample) | 5.750 → 4.556 | 5.802 → 4.434 |
| Light | 1000 | 64 | 660,224 | 800 | 5 epoch (10만 자, train 1,282 / val 128 sample) | 7.094 → 5.458 | 7.063 → 5.633 |
| Basic | 3000 | 128 | | | 실행 안 함 (`RUN_BASIC = False`) | | |

- 실행 환경 (로컬 CPU / Colab GPU 등): 로컬 Mac, PyTorch MPS (Smoke, Light 사전 학습 20초, 감성 분류)
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과): Light, prompt "이 영화는", greedy (`generate`, `temperature=0`, 40 token, `model.eval()` 후) → "이 영화는건가 있는 ㅇ� 정말 개도 아쉬이 없는거지않는 OOO�이 있는 OOO�이 없는건 정말" (앞 60자). 문장이 되지는 않고 자주 나온 말을 이어 붙이는 수준임
  - `generate`는 `model.eval()`을 부르지 않아서 학습 직후 그대로 돌리면 dropout(0.1)이 켜진 채라 greedy인데도 실행마다 결과가 달랐음. 같은 checkpoint로 train 모드 3번은 모두 다르고 eval 모드 3번은 모두 같았음
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch): 마지막 block + `final_norm` + 새 head만 학습, batch 16, lr 5e-4, AdamW
  - Smoke backbone: train 2,000 / val 500개, max_length 32, 2 epoch. 학습 parameter 50,050 / 121,090 (head 교체 후 전체)
  - Light backbone: train 4,000 / val 800개, max_length 64, 3 epoch. 학습 parameter 198,402 / 532,482
- 감성 분류 loss, 관찰 정확도, 예측 예시: 정확도는 `eval_iter=5`라 평가 batch 5개만 쓴 값 (train 80개, val 320개 sample)
  - Smoke: train loss 0.700 → 0.691, val loss 0.732 → 0.699 (ln 2 = 0.693). 마지막 epoch train 55.00%, val 49.69%라 사실상 찍는 수준. 예측 예시 5개 중 2개 맞음
  - Light: train loss 0.865 → 0.549, val loss 0.812 → 0.690 (중간에 0.742까지 오른 적 있음). val 정확도 56.56% → 56.88% → 59.69%, train 정확도 50.00% → 65.00% → 77.50%. train만 좋아지고 val은 거의 안 올라서 과적합 기미. 예측 예시 5개 중 3개 맞고, 5개 중 4개를 "긍정"으로 예측함
  - 마지막 non-pad 위치는 pad 길이가 달라도 결과가 같았고(True), 교재의 `[:, -1, :]`는 달랐음(False)

---

## 5. 오류와 해결

| 증상 (오류 메시지) | 최소 입력 | 실제 tensor 상태·실패한 불변조건 | 원인 | 수정 후 검증 |
|---|---|---|---|---|
| | | | | |

---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| | | | |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
