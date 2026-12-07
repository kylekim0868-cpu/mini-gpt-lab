# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
|---|---|---|---|
|301|3조|김영민|구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md파일로 리뷰|
|301|3조|김민희|구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md파일로 리뷰|
|301|3조|백찬|구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md파일로 리뷰|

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
- `get_pair_counts()`: 인접한 Token Pair를 튜플로 구성하고 딕셔너리를 통해 등장 빈도를 계산했다. 빈도 계산 시 겹치는 Pair도 포함한다.
- `merge_pair()`: 병합에 사용된 Token이 다시 사용되지 않도록 구현했다. 원본 리스트를 변경하지 않고 새로운 리스트를 반환하도록 했다.
- `train()`: 가장 빈도가 높은 Pair를 선택하여 병합하고 새로운 Token을 Vocabulary에 등록한다. 목표 Vocabulary 크기에 도달하거나 병합할 Pair가 없거나 최대 빈도가 2 미만이면 학습을 종료한다.

**구현 시 판단한 부분**

- `merges`는 특정 Pair를 조회하기보다 학습된 병합 규칙을 순서대로 적용하기 때문에 리스트를 유지했다.
- 초기 Vocabulary 크기와 병합 순서를 통해 새로운 Token ID를 구할 수 있으므로 `merges`에는 병합 대상인 Pair만 저장한다.
- `encode()`에서 임의로 새로운 Token ID를 생성하면 학습된 모델의 Embedding Table 범위를 벗어날 수 있다. 따라서 학습된 Vocabulary와 병합 규칙을 유지해야 한다.
### 2.2 Dataset (`GPTDatasetV1`)·Embedding
- `GPTDatasetV1`: Sliding Window를 통해 Input과 Target을 한 칸씩 어긋나게 구성하고 Tensor로 변환하여 저장한다.
- DataLoader: 개별 학습 샘플을 Batch 단위로 묶어 전달한다.
- Embedding: Token 벡터와 위치 벡터를 원소별로 더하여 (B, T, C) 형태의 입력을 구성한다.

**구현 시 판단한 부분**

- Target까지 확보하기 위해 순회 종료 조건을 `len(token_ids) - max_length`로 설정했다.
- Input과 Target을 각각 리스트에 누적하고 동일한 인덱스로 학습 샘플의 대응 관계를 유지했다.
- stride는 데이터 활용도와 연산 비용 사이에 Trade-off가 존재한다.
- Batch 내부의 학습 샘플은 서로 문맥을 공유하지 않는다.
- Positional Embedding은 동일한 위치 벡터를 공유하므로 Broadcasting을 통해 각 샘플에 더할 수 있다.
### 2.3 Attention (single-head, causal multi-head)
#### 2.3.1 Single-Head Attention (`scaled_dot_product_attention`)

- Query와 Key의 내적을 통해 Attention Score를 계산한다.
- Causal Mask를 적용하여 미래 Token의 정보 참조를 제한한다.
- Scaling과 Softmax를 통해 Attention Weight를 계산한다.
- Dropout 적용 여부에 따라 Value의 가중합을 계산하여 Context Vector를 생성한다.

**구현 시 판단한 부분**

- Q, K, V를 분리하여 Token의 참조 비중과 전달할 벡터 표현을 각각 학습할 수 있도록 한다.
- Key 벡터 차원의 제곱근으로 Attention Score를 나누어 Softmax 포화 현상과 Gradient 감소를 완화한다.
- Softmax 이전에 미래 Token의 Score를 -inf로 변경하여 별도의 재정규화 없이 미래 Token의 Attention Weight를 0으로 만든다.
- Day 5의 Multi-Head Attention에서도 재사용할 수 있도록 Batch와 Head 축에 의존하지 않고 마지막 두 축을 기준으로 연산한다.
- Mask의 생성과 적용 책임을 분리하고 외부에서 전달받은 Mask를 Broadcasting하여 적용한다.
- Dropout 적용 이후에는 각 행의 합이 1이라는 조건이 성립하지 않을 수 있으므로 Context Vector 계산에 사용하는 Weight와 반환하는 Weight를 구분한다.

#### 2.3.2 Multi-Head Attention

- 기존 Single-Head Attention을 확장하여 여러 Head에서 독립적으로 문맥 정보를 계산하도록 구현했다.
- 각 Head마다 Attention 함수를 반복 호출하는 대신 Q, K, V Projection 결과를 4차원 Tensor로 분리하고, Batched Matrix Multiplication을 통해 한 번에 Attention 연산을 수행하도록 구성했다.

**구현 흐름**
```text
Input Embedding
       ↓
Q, K, V Projection
       ↓
Head 분리 (view)
       ↓
축 교환 (transpose)
       ↓
Scaled Dot-Product Attention (Day 4 재사용)
       ↓
축 복원 (transpose)
       ↓
Head 결합 (contiguous + view)
       ↓
Output Projection
```

**구현 시 판단한 부분**

- **Attention 함수 재사용:** Head별로 함수를 반복 호출하지 않고 Batch와 Head 축을 유지한 상태에서 행렬곱을 수행하도록 구현했다.
- **Mask 처리:** 모든 Batch와 Head에 동일한 Causal Mask가 적용되므로 (T, T) 크기의 Mask를 Broadcasting하여 사용하도록 구성했다.
- **Head 결합:** 서로 다른 Token의 정보가 섞이지 않도록 transpose()로 축을 복원한 후 contiguous()와 view()를 사용하여 동일한 Token의 Head 정보를 결합하도록 했다.
- **메모리 복사:** 불필요한 데이터 복사를 줄이기 위해 transpose()로 축을 변경하고, view()를 사용하기 직전에 contiguous()를 적용하도록 구성했다.


### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)
### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

---

## 3. 검증 결과

### 2.1 BPE 
    - `TestGetPairCounts`: 단위 테스트 통과
    - `TestMergePair`: 단위 테스트 통과
    - `TestTrain`: 손으로 계산한 병합 순서 및 Vocabulary 매핑 검증 진행
### 2.2 Dataset·Embedding
    - Input과 Target의 길이 및 한 칸 차이 확인
    - stride에 따른 샘플 수와 중복 Token 비교
    - Embedding 전후 Shape을 예시로 계산
### 2.3 Attention
    - Q, K, V 및 Attention 연산 단계별 Shape를 손으로 계산
    - Attention Score 간의 차이에 따른 Softmax 출력값 비교
    - Causal Mask 적용 전후의 Attention Weight 및 행의 합 비교
    - 미래 Token의 Value를 변경했을 때 이전 Token의 Context Vector가 유지되는지 손으로 계산
    - 3차원 및 4차원 Tensor의 전치와 행렬곱 결과 Shape 확인
    - Dropout 적용 전후의 Attention Weight 및 행의 합 비교
    - Head 분리 및 결합: 지정된 Shape 유지 
    - Attention Weight: (B, H, T, T) 유지 
    - Causal Mask 활성화: 미래 Token 참조 차단
    - Causal Mask 비활성화: 미래 Token 참조 허용 
    - Causality: 미래 Token 변경 시 과거 출력 유지 
    - Gradient 전달: 학습 가능한 파라미터에 Gradient 전달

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
| Tensor 덮어쓰기 | 반복문에서 Tensor 대입 | 이전 학습 샘플이 유지되지 않음 | 리스트에 추가하지 않고 객체를 대체함 | `append()`로 수정, 코드 검토 |
| `test_mask_off_sees_future` 실패 | `causal_mask=False` | Mask가 비활성화되어도 미래 Token을 참조하지 못함 | `else`에서 `self.mask`를 전달함 | `None` 전달로 수정, 테스트 재검증 필요 |
| `test_changing_future_does_not_change_past` 실패 | Head 2개 이상, 미래 Token 변경 | 출력 Shape는 정상이지만 서로 다른 Token의 Context Vector가 섞여 과거 출력의 불변조건을 위반함 | Head 결합 전 `transpose(1, 2)` 누락 | `(B, H, T, D)` → `(B, T, H, D)`로 축 교환 후 `contiguous().view()` 적용, 테스트 재검증 필요 |
---

## 6. 참고와 AI 사용

AI 사용 자체는 감점 사유가 아닙니다. 사용 사실과 검증 과정을 기록합니다.

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
|AI-ChatGPT|처음에는 레이블이 없는 데이터로 학습한다는 것이 정답 없이 학습한다는 의미라고 생각했다. 그런데 정답 없이 어떻게 Loss를 계산하고 역전파를 수행할 수 있을까?|교재 참고|AI 대답: 정답을 먼저 구성하고, 다음 토큰을 정확하게 예측하기 위해 학습하는 과정에서 문맥을 파악하는 능력이 형성|
| TypeError | `merges[best_pair] = new_id` | 리스트 자료구조에 맞는 접근 | 튜플을 리스트의 인덱스로 사용 | `append()` 사용 |
| AssertionError | `test_merges_match_hand_calculation` | Pair만 순서대로 저장 | 새로운 Token ID까지 함께 저장 | `merges.append(best_pair)`로 변경 |
| ValueError: max() iterable argument is empty | 빈 `counts` | 병합 가능한 Pair가 존재해야 함 | 빈 딕셔너리에 `max()` 호출 | `max()` 호출 전 빈 값 검사 |
| 병합 횟수 불일치 (기대 3회, 실제 7회) | 최대 빈도 1 | 빈도 2 미만이면 중단 | 종료 조건 누락 | 빈도 검사 조건 추가 |
| KeyError: b'aaab' | `token_to_id[b"aaab"]` | 양방향 Vocabulary 매핑 유지 | 역방향 매핑 누락 또는 오류 | `token_to_id` 갱신 필요 |
| AI-ChatGPT | Sliding Window의 순회 종료 조건 | 반복 횟수와 stride를 기준으로 접근 | 예시 Token 시퀀스로 Input·Target 범위 확인 |
| AI-ChatGPT | Embedding의 차원과 ndim | 전체 Token 개수를 기준으로 Shape 계산 | (B, T, C) 구조와 벡터 개수를 손으로 계산 |
| AI-ChatGPT | Positional Embedding의 필요성 | 배열의 인덱스만으로 위치를 구분할 수 있다고 생각함 | Day 4 Attention 연산에서 검증 예정 |

---

## 7. 회고

- 이해한 개념:
- 남은 질문:
- 다시 구현할 때 확인할 것:
