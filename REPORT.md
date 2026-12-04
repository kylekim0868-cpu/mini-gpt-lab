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

### 설명

![(B, T, C) 구조](docs/day3_btc.png)

**1. Text → Token**

문자열을 그대로 모델의 연산에 사용할 수 없으므로 UTF-8 byte로 변환한 뒤 BPE를 적용하여 Token ID 목록을 생성한다. BPE는 자주 등장하는 인접 토큰 쌍을 병합하면서 vocabulary와 병합 규칙을 구성한다.

**2. Token → Dataset**

Token ID 목록을 일정한 길이로 나누고, Input보다 한 칸 뒤의 토큰을 Target으로 설정한다. 이를 통해 각 위치에서 다음 토큰을 예측하는 학습 데이터를 구성한다. Input과 Target의 차원은 각각 `(B, T)`이다.

**3. Embedding**

Token ID는 단순한 식별 번호이므로 Token Embedding을 통해 각 토큰을 C차원의 벡터로 변환한다. 여기에 Position Embedding을 더하여 토큰의 위치 정보도 함께 전달한다. 결과적으로 `(B, T)`가 `(B, T, C)`로 변환된다.

**4. Causal Multi-Head Self-Attention**

Embedding을 Q, K, V로 변환하고 여러 Head로 나누어 토큰 간의 관계를 계산한다. Q와 K를 통해 각 토큰이 다른 토큰을 얼마나 참고할지 결정하고, 해당 가중치를 V에 적용하여 문맥 정보를 반영한다.

Causal Mask를 적용하여 현재 위치보다 뒤에 있는 토큰은 참고하지 못하도록 제한한다. Attention 가중치의 차원은 `(B, H, T, T)`이며, 각 Head의 결과를 결합하면 다시 `(B, T, C)`가 된다.

**5. Transformer Block**

Transformer Block은 Attention과 MLP를 중심으로 구성된다.

Attention에서는 토큰 간의 관계를 반영하고, MLP에서는 Attention을 통해 얻은 정보를 각 토큰 내부에서 가공한다. LayerNorm은 각 토큰 벡터의 값을 정규화하여 연산을 안정화하고, Residual Connection은 각 연산의 결과를 기존 입력에 더하여 정보를 전달한다.

이러한 Block을 N번 반복하면서 문맥 정보를 반영한 벡터를 만들어 간다. Block을 통과하더라도 차원은 `(B, T, C)`로 유지된다.

**6. GPT → Logits**

마지막 Transformer Block의 결과에 Final LayerNorm을 적용한 뒤 Output Head를 통과시킨다.

Output Head는 각 토큰의 C차원 벡터를 vocabulary 크기인 V개의 후보 점수(Logits)로 변환한다. 따라서 최종 출력의 차원은 `(B, T, V)`가 되며, 각 위치에서 다음에 등장할 토큰의 후보별 점수를 확인할 수 있다.

**7. Loss와 Generation**

학습 과정에서는 각 위치의 Logits와 Dataset에서 구성한 실제 Target을 이용해 Cross Entropy Loss를 계산한다. 실제 정답 토큰에 높은 확률을 부여할수록 Loss는 작아진다. 이후 역전파와 Optimizer를 통해 모델의 가중치를 업데이트한다.

문장 생성 과정에서는 마지막 위치의 Logits를 사용하여 다음 토큰을 선택한다. 생성한 토큰을 기존 Input에 추가하고 다시 다음 토큰을 예측하는 과정을 반복한다. 이때 Temperature와 Top-K 등을 이용하여 토큰 선택에 사용되는 확률 분포를 조절할 수 있다.

**8. Classification**

다음 토큰을 예측하던 Output Head를 감성 분류를 위한 2개 클래스의 Output Head로 교체한다. 각 문장에서 마지막 non-pad 위치의 출력을 선택하여 `(B, 2)` 형태의 Logits를 얻는다.

이를 실제 감성 분류 Label과 비교하여 학습함으로써 기존 GPT의 문맥 처리 구조를 문장 분류에 활용할 수 있다.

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

- 전체 테스트 결과 (`python tools/selfcheck.py --all`):
- 초기 loss와 `ln(vocab_size)` 비교: ____ vs ____
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험):
- tiny-batch overfit: 초기 loss ____ -> 최종 loss ____ (____ step)

---

## 4. 규모별 실행

완료하지 못한 규모는 중단한 위치, 실행 환경, 확인한 결과를 기록합니다.

| 규모 | vocab | context | parameter 수 | step | 실행 범위 | train loss 변화 | validation loss 변화 |
|---|---:|---:|---:|---:|---|---|---|
| Smoke | 300 | 32 | | | | | |
| Light | 1000 | 64 | | | | | |
| Basic | 3000 | 128 | | | | | |

- 실행 환경 (로컬 CPU / Colab GPU 등):
- loss curve: (이미지 첨부)
- 완료한 가장 큰 규모의 생성 예시 (prompt, 생성 방식, 결과):
- 감성 분류 실행 조건 (backbone, 데이터 수, max_length, epoch):
- 감성 분류 loss, 관찰 정확도, 예측 예시:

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
