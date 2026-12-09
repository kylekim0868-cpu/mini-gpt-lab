# REPORT — mini GPT LLM 구현

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성합니다.

## 0. 반·팀원

| 반   | 팀명 | 팀원  | 구현·리뷰 방식                                                                |
| --- | -- | --- | ----------------------------------------------------------------------- |
| 301 | 3조 | 김영민 | 구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md 파일로 리뷰 |
| 301 | 3조 | 김민희 | 구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md 파일로 리뷰 |
| 301 | 3조 | 백찬  | 구현: Day별 TODO 코드 구현 / 리뷰: Day별 코어타임 때 LEARNING_LOG.md, REPORT.md 파일로 리뷰 |

---

## 1. 전체 흐름

text -> token -> Dataset -> attention -> GPT -> loss·classification이 어떻게 연결되는지 설명합니다.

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

### ① BPE — 자연어의 수치화

- UTF-8 Byte 변환 및 빈도 기반 Token Pair 병합
- Vocabulary 구성 및 Token ID 변환

### ② Dataset — 학습 데이터 구성

- Sliding Window를 통한 Input·Target 생성
- 한 칸씩 어긋난 시퀀스를 이용한 자기지도학습

### ③ Embedding — 벡터 표현

- Token Embedding: Token ID를 학습 가능한 벡터로 변환
- Positional Embedding: Token의 위치 정보 반영

### ④ Attention — 문맥 표현 계산

- Q, K, V를 이용한 Token 간 관계 계산
- Causal Mask를 통한 미래 Token 참조 제한
- Multi-Head Attention을 통한 다양한 문맥 표현 계산

### ⑤ Transformer Block — 문맥 표현 변환

- Attention: Token 간 정보 교환
- FeedForward: Token별 Feature 변환
- LayerNorm: Feature 정규화
- Residual Connection: 기존 표현을 더하고 Gradient 전달 보조

### ⑥ GPT — 사전 학습 및 생성

- Output Head: 문맥 벡터를 Vocabulary 크기의 Logits로 변환
- Cross Entropy: 다음 Token 예측 오차 계산
- Backpropagation 및 Optimizer: 모델 파라미터 학습
- Generation: 다음 Token을 생성하고 입력에 추가하는 과정 반복

### ⑦ Fine-tuning — 감성 분류

- 사전 학습된 Backbone 재사용
- Classification Head 교체 및 일부 계층 Unfreeze
- 마지막 non-pad 위치의 Logits를 이용한 리뷰 단위 분류

**핵심:** 동일한 GPT Backbone을 사용하지만 사전 학습과 감성 분류는 예측 대상, Loss 계산 단위, 학습 대상 파라미터가 다르다.

---

## 2. 핵심 구현

판단한 지점과 틀리기 쉬운 부분을 씁니다.

### 2.1 BPE (`get_pair_counts`, `merge_pair`, `train`)

- `get_pair_counts()`: 인접한 Token Pair를 튜플로 구성하고 딕셔너리를 통해 등장 빈도를 계산했다. 빈도 계산 시 겹치는 Pair도 포함한다.
- `merge_pair()`: 병합에 사용된 Token이 다시 사용되지 않도록 구현했다. 원본 리스트를 변경하지 않고 새로운 리스트를 반환하도록 했다.
- `train()`: 가장 빈도가 높은 Pair를 선택하여 병합하고 새로운 Token을 Vocabulary에 등록한다. 목표 Vocabulary 크기에 도달하거나 병합할 Pair가 없거나 최대 빈도가 2 미만이면 학습을 종료한다.

**구현 시 판단한 부분**

- **자료구조 선택:** `merges`는 병합 규칙을 순서대로 적용해야 하므로 리스트를 유지했다.
- **저장 데이터 범위:** 초기 Vocabulary 크기와 병합 순서를 통해 새로운 Token ID를 구할 수 있으므로 병합 대상 Pair만 저장하도록 했다.
- **종료 조건:** 병합 가능한 Pair가 없거나 최대 빈도가 2 미만인 경우 학습을 종료하도록 조건을 수정했다.

### 2.2 Dataset (`GPTDatasetV1`)·Embedding

- `GPTDatasetV1`: Sliding Window를 통해 Input과 Target을 한 칸씩 어긋나게 구성하고 Tensor로 변환하여 저장한다.
- DataLoader: 개별 학습 샘플을 Batch 단위로 묶어 전달한다.
- Embedding: Token 벡터와 위치 벡터를 원소별로 더하여 (B, T, C) 형태의 입력을 구성한다.

**구현 시 판단한 부분**

- **순회 범위:** Input의 마지막 Token 이후에 Target으로 사용할 Token이 하나 더 필요하므로 종료 조건을 `len(token_ids) - max_length`로 설정했다.
- **데이터 저장:** 반복문에서 Tensor를 덮어쓰는 문제가 발생하여 Input과 Target을 각각 리스트에 `append()`하는 방식으로 변경했다.

### 2.3 Attention (single-head, causal multi-head)

#### 2.3.1 Single-Head Attention (`scaled_dot_product_attention`)

- Query와 Key의 내적을 통해 Attention Score를 계산한다.
- Causal Mask를 적용하여 미래 Token의 정보 참조를 제한한다.
- Scaling과 Softmax를 통해 Attention Weight를 계산한다.
- Dropout 적용 여부에 따라 Value의 가중합을 계산하여 Context Vector를 생성한다.

**구현 시 판단한 부분**

- **함수 재사용:** Multi-Head Attention에서도 기존 Attention 함수를 사용할 수 있도록 마지막 두 축을 기준으로 행렬곱을 수행하도록 구성했다.
- **반환값 구분:** Dropout 적용 이후 Attention Weight의 행의 합이 1이 아닐 수 있으므로 Context Vector 계산에 사용하는 Weight와 반환하는 Weight를 구분했다.

#### 2.3.2 Multi-Head Attention

- 기존 Single-Head Attention을 확장하여 여러 Head에서 독립적으로 문맥 정보를 계산하도록 구현했다.
- Q, K, V Projection 결과를 4차원 Tensor로 분리하고 Batched Matrix Multiplication을 통해 Attention 연산을 수행하도록 구성했다.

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

- **연산 방식:** Head별로 Attention 함수를 반복 호출하는 대신 Batch와 Head 축을 유지한 상태에서 Batched Matrix Multiplication을 수행하도록 구성했다.
- **Mask 비활성화:** `causal_mask=False`인 경우에도 Mask가 전달되는 문제가 발생하여 `None`을 전달하도록 수정했다.
- **Head 결합:** 출력 Shape가 정상임에도 미래 Token을 변경했을 때 과거 Token의 출력이 변경됐다. Token과 Head의 대응 관계를 유지하기 위해 Head 결합 전에 `transpose(1, 2)`를 적용했다.
- **Tensor 메모리 처리:** `transpose()`로 축을 변경한 후 Head 결합에 필요한 `view()`를 사용하기 직전에 `contiguous()`를 적용했다.

### 2.4 Block·GPT (LayerNorm, FeedForward, TransformerBlock, GPTModel, `calc_loss_batch`, generation)

#### 2.4.1 LayerNorm

- 각 Token의 Feature 축을 기준으로 평균과 분산을 계산하고 정규화를 수행하도록 구현했다.
- 학습 가능한 Scale과 Shift 파라미터를 사용하여 정규화된 표현을 다시 조정할 수 있도록 했다.

#### 2.4.2 FeedForward

- Linear 연산을 통해 Embedding Dimension을 확장하고 GELU 활성화 함수를 적용한 뒤 기존 차원으로 복원하도록 구현했다.

```text
(B, T, C)
-> Linear(C, 4C)
-> GELU
-> Linear(4C, C)
-> (B, T, C)
```

#### 2.4.3 TransformerBlock

- LayerNorm, Multi-Head Attention, FeedForward, Dropout, Residual Connection을 연결하여 하나의 Transformer Block을 구성했다.

```text
입력 x
  -> LayerNorm
  -> Multi-Head Attention
  -> Dropout
  -> 입력 x와 합산
  -> LayerNorm
  -> FeedForward
  -> Dropout
  -> FeedForward 이전 입력과 합산
```

#### 2.4.4 GPTModel

- Token Embedding, Positional Embedding, Dropout, Transformer Blocks, Final LayerNorm, Output Head를 연결하여 GPTModel을 구성했다.

```text
Input IDs                        (B, T)
Token Embedding                  (B, T, C)
Position Embedding               (T, C)
Embedding 합산                    (B, T, C)
Transformer Blocks               (B, T, C)
Final LayerNorm                  (B, T, C)
Output Head                      (B, T, V)
```

**구현 시 판단한 부분**

- **입력 길이 처리:** `in_idx.shape` 전체를 Sequence Length로 사용했던 부분을 수정하고, Batch Size와 Sequence Length를 분리하여 실제 입력 길이만큼 Positional Embedding을 조회하도록 했다.

#### 2.4.5 Loss (`calc_loss_batch`)

- Input Batch와 Target Batch를 지정된 Device로 이동한다.
- 모델의 Forward를 통해 다음 Token에 대한 Logits를 계산한다.
- Logits와 Target의 Shape를 Cross Entropy가 요구하는 형태로 변환하고 평균 Loss를 반환한다.

| 구분     | 변환 전      | 변환 후       |
| ------ | --------- | ---------- |
| Logits | (B, T, V) | (B × T, V) |
| Target | (B, T)    | (B × T,)   |
| Loss   | -         | Scalar     |

**구현 시 판단한 부분**

- **Tensor 변환 방식:** Logits와 Target의 대응 관계를 유지하기 위해 Logits에는 `flatten(0, 1)`을 적용하고 Target에는 `flatten()`을 적용했다. Vocabulary 축은 유지하도록 했다.

#### 2.4.6 Generation (`generate_text_simple`)

- 입력 Token 시퀀스에 대한 Forward를 수행하고 마지막 위치의 Logits를 사용하여 다음 Token을 선택한다.
- 생성된 Token을 기존 입력 시퀀스에 추가하고 같은 과정을 반복하도록 구현했다.

```text
Input Token IDs
-> Context Length 범위로 제한
-> GPTModel Forward
-> 마지막 위치 Logits 선택
-> argmax
-> 기존 Token 시퀀스에 추가
-> 반복
```

**구현 시 판단한 부분**

- **Context 범위 처리:** 입력 Token 개수보다 Context Length가 큰 경우 단일 음수 인덱싱으로 IndexError가 발생했다. `idx[:, -context_size:]`로 변경하여 입력 길이와 관계없이 최근 Context 범위를 가져오도록 했다.

### 2.5 분류 (`prepare_for_classification`, `last_token_logits`)

#### 2.5.1 분류 모델 준비 (`prepare_for_classification`)

- 사전 학습된 GPTModel의 모든 파라미터를 동결한다.
- 기존 Output Head의 입력 차원을 유지하고 출력 차원을 `num_classes`로 변경한다.
- 마지막 Transformer Block과 Final LayerNorm의 동결을 해제한다.
- 기존 모델을 재사용하여 감성 분류 Fine-tuning이 가능한 상태로 변경한다.

**학습 대상 파라미터**

| 모듈                                | 학습 여부    |
| --------------------------------- | -------- |
| Token Embedding                   | Freeze   |
| Position Embedding                | Freeze   |
| 마지막 Block을 제외한 Transformer Blocks | Freeze   |
| 마지막 Transformer Block             | Unfreeze |
| Final LayerNorm                   | Unfreeze |
| 새로운 Classification Head           | Unfreeze |

**구현 시 판단한 부분**

- **입력 차원 참조:** 모델 설정에서 `emb_dim`을 별도로 가져오는 대신 기존 Output Head의 `in_features`를 사용하여 입력 차원을 설정했다.
- **Freeze 순서:** 새로운 Classification Head까지 동결되는 것을 방지하기 위해 기존 모델의 파라미터를 먼저 동결한 후 Output Head를 교체하도록 했다.

#### 2.5.2 마지막 유효 Token의 Logits 추출 (`last_token_logits`)

- 모델의 전체 Logits를 계산한다.
- Boolean Mask를 이용하여 Padding이 아닌 유효 Token을 구분한다.
- Token 축을 합산하여 리뷰별 유효 Token의 개수를 계산한다.
- 유효 Token 개수에서 1을 빼 마지막 유효 Token의 인덱스를 구한다.
- 모든 Token이 Padding인 경우 `clamp(min=0)`으로 인덱스를 0으로 변경한다.
- Advanced Indexing을 이용하여 각 리뷰의 마지막 유효 위치에 해당하는 Logits를 추출한다.

**구현 흐름**

```text
Input IDs                       (B, T)
-> GPTModel                     (B, T, 2)

Input IDs
-> Boolean Mask                 (B, T)
-> 유효 Token 개수               (B,)
-> 마지막 유효 Token 인덱스       (B,)

전체 Logits + 마지막 유효 위치
-> 리뷰별 Logits 추출            (B, 2)
```

**구현 시 판단한 부분**

- **유효 Token 탐색:** 오른쪽 Padding을 사용하는 조건에서 Boolean Mask와 `sum(dim=1)`을 이용하여 리뷰별 마지막 유효 Token의 위치를 계산하도록 했다.
- **경계 조건 처리:** 모든 Token이 Padding인 경우 인덱스가 -1이 되므로 `clamp(min=0)`을 적용하여 과제에서 요구하는 첫 번째 위치를 선택하도록 했다.
- **Logits 추출 방식:** 리뷰별 인덱스와 마지막 유효 Token의 인덱스를 대응시켜 Advanced Indexing으로 필요한 Logits를 한 번에 추출하도록 했다.

#### 2.5.3 사전 학습과 감성 분류의 학습 방식 비교

| 구분              | 사전 학습               | 감성 분류                                |
| --------------- | ------------------- | ------------------------------------ |
| 학습 목적           | 다음 Token 예측         | 리뷰 전체의 긍정·부정 분류                      |
| 정답              | 원본 텍스트의 다음 Token ID | 리뷰의 정답 클래스                           |
| 전체 Logits       | (B, T, V)           | (B, T, 2)                            |
| Loss 계산용 Logits | (B × T, V)          | (B, 2)                               |
| Target Shape    | (B × T,)            | (B,)                                 |
| 개별 Loss 개수      | B × T               | B                                    |
| 평균 Loss         | Scalar              | Scalar                               |
| 학습 방식           | 자기지도학습              | 지도학습                                 |
| 학습 대상           | 사전 학습 모델 파라미터       | 지정된 일부 Backbone과 Classification Head |

두 방식 모두 Cross Entropy를 사용하지만 사전 학습은 각 Token 위치가 하나의 예측 문제이며 감성 분류는 각 리뷰가 하나의 예측 문제다.

감성 분류에서는 분류 정확도를 추가로 측정한다. Accuracy는 정답을 맞힌 비율을 확인하는 지표이며, Cross Entropy는 정답 클래스에 할당한 확률을 바탕으로 오차를 측정한다.

Accuracy는 모델의 성능을 평가하는 데 사용하지만 argmax와 정답 비교 연산을 기반으로 하므로 일반적인 역전파의 학습 목적 함수로 사용하기 어렵다.

---

## 3. 검증 결과

### 3.1 BPE

- `TestGetPairCounts`: 단위 테스트 통과
- `TestMergePair`: 단위 테스트 통과
- `TestTrain`: 손으로 계산한 병합 순서 및 Vocabulary 매핑 검증 진행
- 겹치는 Pair의 빈도 계산과 실제 병합 과정의 차이 확인
- 빈도 2 미만의 Pair에 대한 종료 조건 확인
- 동일한 빈도의 Pair가 존재할 경우 선택 순서 확인

### 3.2 Dataset·Embedding

- Input과 Target의 길이 및 한 칸 차이 확인
- stride에 따른 샘플 수와 중복 Token 비교
- Embedding 전후 Shape를 예시로 계산
- Token Embedding과 Positional Embedding의 Broadcasting 확인
- Batch 내부의 샘플이 독립적으로 처리되는 구조 확인

### 3.3 Attention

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

### 3.4 Block·GPT

#### LayerNorm 및 FeedForward

| 검증 항목               | 검증 내용                             | 결과              |
| ------------------- | --------------------------------- | --------------- |
| LayerNorm 단위 테스트    | Feature 축 정규화 및 입력·출력 Shape 확인    | 4개 통과           |
| FeedForward 단위 테스트  | Feature 차원 확장 및 복원                | 4개 통과           |
| Residual Connection | 입력과 출력의 Shape 일치 및 Gradient 전달 원리 | 개념·코드 검토        |
| TransformerBlock    | Attention과 FeedForward 연결 구조      | Day 7 통합 테스트 수행 |

#### GPTModel·Loss·Generation

실행 명령어:

```bash
python tools/selfcheck.py --day 7 --trace
```

실행 결과:

```text
28 passed in 4.16s
```

Smoke 설정에서 확인한 대표 Tensor 상태는 다음과 같다.

| 검증 항목               | 실제 확인한 Shape |
| ------------------- | ------------ |
| Input IDs           | (2, 8)       |
| Token Embedding     | (2, 8, 64)   |
| Position Embedding  | (8, 64)      |
| Embedding 합산        | (2, 8, 64)   |
| TransformerBlock 출력 | (2, 8, 64)   |
| Final LayerNorm 출력  | (2, 8, 64)   |
| Output Head 출력      | (2, 8, 300)  |
| 모델 전체 파라미터 수        | 140,160개     |

Selfcheck 결과를 통해 Embedding부터 Output Head까지 모듈 간 Shape가 유지되고 Vocabulary 크기에 해당하는 Logits가 생성되는 것을 확인했다.

또한 Causal Mask가 적용된 Attention Score에서 미래 Token 위치가 -inf로 설정되고 Softmax 이후 해당 위치의 Attention Weight가 0이 되는 것을 확인했다.

- Logits의 마지막 Vocabulary 축을 유지한 상태에서 Batch 축과 Token 축을 Flatten하도록 구현했다.
- Target은 개별 Token 위치와 대응할 수 있도록 1차원 Tensor로 변환했다.
- Generation에서 마지막 위치의 Logits로 다음 Token을 선택하고 기존 Token 시퀀스에 추가하도록 구현했다.
- Day 7 Selfcheck 전체 테스트 28개 통과를 확인했다.

### 3.5 분류

#### `prepare_for_classification`

| 검증 항목                 | 기대 결과                                                  |
| --------------------- | ------------------------------------------------------ |
| Output Head 교체        | 입력 차원 유지, 출력 차원 num_classes                            |
| Backbone 동결           | 앞쪽 Transformer Blocks 및 Embedding의 requires_grad=False |
| 마지막 Block 동결 해제       | requires_grad=True                                     |
| Final LayerNorm 동결 해제 | requires_grad=True                                     |
| Classification Head   | requires_grad=True                                     |

전체 Fine-tuning 테스트와 Day 8 Selfcheck의 통과를 확인했다. 개별 테스트별 입력 및 Assertion 내용은 별도 확인이 필요하다.

#### `last_token_logits`

| 테스트                                       | 검증 목적                           | 결과   |
| ----------------------------------------- | ------------------------------- | ---- |
| `test_uses_last_non_pad_position`         | 마지막 non-pad 위치의 Logits 선택       | PASS |
| `test_matches_manual_position`            | 직접 지정한 위치의 Logits와 구현 결과 일치     | PASS |
| `test_all_pad_sample_uses_first_position` | 모든 Token이 Padding일 때 첫 번째 위치 선택 | PASS |

실행 결과:

```text
tests/test_finetune.py::TestLastTokenLogits::test_uses_last_non_pad_position PASSED
tests/test_finetune.py::TestLastTokenLogits::test_matches_manual_position PASSED
tests/test_finetune.py::TestLastTokenLogits::test_all_pad_sample_uses_first_position PASSED
```

추가 실행:

```bash
pytest tests/test_finetune.py -v
python tools/selfcheck.py --day 8
```

- 전체 Fine-tuning 테스트: 통과
- Day 8 Selfcheck: 통과
- 2026-12-09 Colab에서 모델·분류 테스트를 함께 실행: `tests/test_model.py tests/test_finetune.py` → **32 passed in 4.55s**. 이 수치를 저장소 전체 테스트 결과와 구분한다.

개별 함수의 구현이 과제에서 요구하는 조건을 충족하는 것과 실제 데이터에서 모델이 충분한 감성 분류 성능을 달성하는 것은 별개의 검증 대상이다.

### 전체 검증 결과

- 2026-12-09 로컬 CPU에서 `python -B tools/selfcheck.py --all` 실행: **84 passed in 14.16s**, 프로세스 종료 코드 0.
- Selfcheck의 Smoke Shape Trace도 `(2, 8) → (2, 8, 300)`, 파라미터 140,160개를 확인했다. 함께 출력되는 개념 질문은 자동 채점하지 않으므로 질문에 대한 자기 설명까지 통과했다는 뜻은 아니다.
- 초기 loss와 `ln(vocab_size)` 비교: Smoke 모델에서 **5.846**, `ln(300) ≈ 5.704`, Logits Shape `(4, 16, 300)`을 확인했다. 이는 아래 사전 학습 표의 첫 Loss 기록과 별도 검사다.
- causal mask 확인 (mask 적용 전·후 attention matrix, 미래 token 변경 실험): 손계산 및 Day 7 Trace를 통해 미래 Token의 참조 제한 확인
- tiny-batch overfit: 고정된 임의 입력·정답 batch `(2, 8)`을 AdamW `lr=3e-3`으로 **200 step** 학습하여 Loss **5.718 → 0.0030**을 확인했다.

| 규모    | vocab_size | 균등 확률 가정 시 초기 Loss |
| ----- | ---------: | -----------------: |
| Smoke |        300 |    ln(300) ≈ 5.704 |
| Light |      1,000 |  ln(1,000) ≈ 6.908 |
| Basic |      3,000 |  ln(3,000) ≈ 8.006 |

위 표의 `ln(vocab_size)`는 이론적인 비교 기준이다. Smoke의 실제 초기 측정값 5.846과 비교했으며 Light·Basic의 별도 무학습 초기 Loss 검사는 기록하지 않았다.

Tiny-batch overfit은 작은 데이터에서 Loss가 감소하는지 확인하여 학습 파이프라인과 Gradient 전달을 검증하는 과정이다. 해당 결과만으로 모델의 일반화 성능을 판단할 수는 없다.

---

## 4. 규모별 실행

### 4.1 실행 환경과 기록 범위

2026-12-09까지 실행한 Smoke·Light·Basic 결과를 기록했다. 사전 학습과 Light 분류는 Apple Silicon Mac의 로컬 CPU에서, Basic 분류는 VS Code에 연결한 Colab Tesla T4 GPU에서 수행했다. Basic 사전 학습 결과를 Colab으로 옮겨 사용했으며 BPE나 사전 학습을 다시 실행하지 않았다.

- 로컬 Python 환경: `mnist-nn`, Python 3.12.16, PyTorch 2.15.0.
- Basic 분류 환경: Python 3.13.16, PyTorch 2.11.0+cu130, CUDA 13.0, Tesla T4.
- Basic 분류에 사용한 구현: `ym/dev`, commit `62dff225969ff93a61c290a96308e877b9d1a7f3`.
- 근거: 노트북 실행 출력, 저장된 loss 그림, Colab의 `basic_sentiment_metrics.json`. 그림에서 읽은 근삿값과 실행 로그의 수치를 구분했다.

### 4.2 사전 학습 조건과 Loss

| 규모 | vocab | context | emb_dim / head / block | 전체 parameter 수 | batch | epoch | step/epoch → 총 업데이트 | Train Loss: 첫 기록 → 마지막 기록 | Validation Loss: 첫 기록 → 마지막 기록 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| Smoke | 300 | 32 | 64 / 4 / 2 | 140,160 | 4 | 1 | 67 → 67 | 약 5.7 → 약 4.6 (그림) | 약 5.8 → 약 4.4 (그림) |
| Light | 1,000 | 64 | 128 / 4 / 2 | 660,224 | 8 | 5 | 160 → 800 | 7.058 → 5.440 | 7.064 → 5.633 |
| Basic | 3,000 | 128 | 192 / 6 / 4 | 2,954,112 | 16 | 2 | 392 → 784 | 약 8.2 → 약 6.8 (그림) | 약 8.2 → 약 6.8 (그림) |

- Smoke는 학습 270개·검증 55개, Light는 학습 1,282개·검증 128개, Basic은 학습 6,281개·검증 557개의 next-token 샘플로 구성됐다. 여기서 샘플은 고정 길이 Token 묶음이며 리뷰 수와 다르다.
- 학습 텍스트 범위는 Smoke 처음 5,000자, Light 처음 100,000자, Basic 설정상 최대 1,500,000자다. 실제 전체 학습 corpus가 1,378,687자이므로 Basic은 그 전체를 사용했다.
- Optimizer는 AdamW, weight decay는 0.1, gradient clip은 1.0이다. Learning rate는 Smoke `1e-3`, Light·Basic `3e-4`다. Light·Basic은 seed 42를 사용했다.
- Loss는 매 업데이트마다 전체 데이터로 계산한 값이 아니다. Smoke는 20 step마다 3 batch, Light는 100 step마다 5 batch, Basic은 200 step마다 10 batch를 평가했다. Light의 위 수치는 step 0과 700의 로그다. Basic 그림의 마지막 기록은 step 600이며 총 784회 업데이트의 최종 모델 평가값과 구분한다.
- Step 0의 Loss도 첫 optimizer 업데이트 후 평가한 값이다. 3장의 별도 초기 Loss 검사와 구분한다. Vocabulary와 Token 분할이 다르므로 서로 다른 규모의 next-token Loss 절댓값만으로 성능 순위를 매기지 않는다.

**소요 시간**

- Light: encode 11.6초, 노트북이 출력한 학습 루프 시간 약 45초, 셀 전체 약 56.6초.
- Basic: BPE 학습 1,427초(23분 47초), encode 405초(6분 45초). 두 값은 별도 단계의 시간이며 모델 학습 시간까지 합친 값이 아니다. Basic 사전 학습 자체의 정확한 소요 시간은 별도로 보존하지 못했다.
- Basic vocabulary는 저장한 `nsmc_bpe_vocab_basic.json`을 재사용하므로 이후 분류 실행에서 BPE를 다시 학습하지 않았다.

**저장된 Loss Curve**

![Smoke 사전 학습 Loss](assets/loss_smoke.png)

![Light 사전 학습 Loss](assets/loss_light.png)

![Basic 사전 학습 Loss](assets/loss_basic.png)

원본 그림을 보존했다. 노트북은 기록 지점 수에 맞춰 `torch.linspace(0, num_epochs, len(tl))`로 Epochs 축을 만들기 때문에 그림의 Epochs 좌표는 실제 평가 step의 epoch 위치와 정확히 일치하지 않는다. 위 업데이트 수·평가 주기와 함께 해석한다.

### 4.3 문장 생성 관찰

| 모델 | Checkpoint | Prompt | 생성 조건 |
| --- | --- | --- | --- |
| Light | `data/light_ckpt.pth` | `이 영화는` | Greedy, 새 Token 40개, context 64 |
| Basic | `data/basic_ckpt.pth` | `이 영화는` | Greedy (`temperature=0.0`), 새 Token 40개, context 128 |

Light 실행 출력의 앞부분:

```text
이 영화는건가 있는 이영화가 있는 이야기이 없는건는건는건는건가 있는건가 있는건가
```

Basic은 저장된 사전 학습 Checkpoint를 별도의 GPTModel에 불러와 추론만 수행했다. 분류용으로 교체한 Head로 문장을 생성하지 않았다. 전체 생성 출력은 다음과 같다.

```text
이 영화는 잘한 느낌을 보고 그려운거운거운가...이 아니라, 이것은 이지.
정말 재미있다. 그려한건, 이것이면 이것은거
```

Light에서는 같은 표현이 반복됐고, Basic에서도 일부 읽을 수 있는 구절은 생겼지만 비문과 반복이 남았다. 이 한 Prompt의 예시만으로 전반적인 생성 품질 향상을 확정하지 않는다. Smoke에서 나온 `�`는 생성된 byte Token 조합이 유효한 UTF-8이 아닐 때 decode가 대체 문자를 사용하는 현상이다. 같은 tokenizer로 `이 영화는 재미있다`를 encode/decode한 왕복 검사에서는 원문이 복원됐다.

### 4.4 감성 분류 조건과 전체 검증 800개 비교

| 측정 항목 | Smoke | Light | Basic |
| --- | --- | --- | --- |
| 사전 학습 Checkpoint | `smoke_ckpt.pth` | `light_ckpt.pth` | `basic_ckpt.pth` |
| 실행 환경 | 로컬 CPU | 로컬 CPU | Colab Tesla T4 |
| 학습 / 검증 리뷰 수 | 2,000 / 500 | 4,000 / 800 | 4,000 / 800 |
| 학습 / 검증 batch size | 16 / 64 | 16 / 64 | 16 / 64 |
| max_length | 32 | 64 | 128 |
| epoch / learning rate | 2 / `5e-4` | 3 / `5e-4` | 3 / `5e-4` |
| 분류 모델 전체 parameter 수 | 121,090 | 532,482 | 2,378,498 |
| 학습 대상 parameter 수 | 50,050 | 198,402 | 445,058 |
| 첫 → 마지막 기록 Train Loss | 기록 미보존 | 0.754 → 0.499 | 0.688 → 0.532 |
| 첫 → 마지막 기록 Validation Loss | 기록 미보존 | 0.795 → 0.691 | 0.747 → 0.694 |
| 학습 중 마지막 출력 Train Accuracy | 52.50% (epoch 위치 미확인) | 76.25% | 78.75% |
| 학습 중 마지막 출력 Validation Accuracy | 49.69% (epoch 위치 미확인) | 58.75% | 62.50% |
| 학습 4,000개 전체 Accuracy | 미측정 | 미측정 | 77.675% (3,107/4,000) |
| **검증 800개 전체 Accuracy** | 미측정 | **59.75% (478/800)** | **62.50% (500/800)** |
| Test Accuracy | 미측정 | 미측정 | 미측정 |
| 분류 셀 전체 소요 시간 | 약 9.8초 | 기록 미보존 | 약 114.6초 |

Light·Basic은 같은 학습 파일 처음 4,000개와 같은 검증 파일 처음 800개를 사용했다. AdamW, weight decay 0.1, 학습 3 epoch, seed 42, 마지막 TransformerBlock·final_norm·분류 Head 학습 조건을 맞췄다. 현재 `prepare_for_classification()` 내부에는 Head 초기화 시 `torch.manual_seed(123)` 호출도 있다. Tokenizer, 모델 구조, max_length, 사전 학습 데이터량·epoch와 실행 환경은 서로 다르므로 모델 크기만의 효과를 분리한 실험은 아니다.

**평가 범위 구분**

- `train_classifier_simple(..., eval_freq=50, eval_iter=5)`의 Loss는 50 step마다 일부 batch를 평가한 평균이다. Light·Basic의 마지막 Loss 기록은 step 700이며 마지막 업데이트는 step 749다.
- 학습 중 epoch 끝의 Accuracy는 train 5 batch(80개), validation 5 batch(320개)만 평가한다. Train은 shuffle되어 epoch별 평가 리뷰가 달라질 수 있다.
- 최종 비교값은 `calc_accuracy_loader(..., num_batches=None)`로 검증 800개 전부를 평가한 값이다. Light의 58.75%와 59.75% 차이는 추가 학습이 아니라 평가 대상이 320개에서 800개로 달라진 결과다.
- 800은 일반적인 평가 표준이 아니라 이번 Light·Basic 실험에서 선택한 검증 subset의 크기다. NSMC 검증 파일 전체나 Test Dataset의 정확도는 아니다.
- Basic의 114.6초는 토크나이저·Checkpoint 로드, 리뷰 토큰 변환, 분류 학습과 전체 train·validation 평가를 포함한다. 저장 완료 출력까지의 시간도 반올림하면 114.6초였다. 순수 GPU 학습 시간으로 해석하지 않는다.

**Epoch별 관찰 Accuracy (train 80개 / validation 320개)**

| Epoch | Light Train | Light Validation | Basic Train | Basic Validation |
| --- | ---: | ---: | ---: | ---: |
| 1 | 68.75% | 54.69% | 53.75% | 57.81% |
| 2 | 72.50% | 55.62% | 68.75% | 59.69% |
| 3 | 76.25% | 58.75% | 78.75% | 62.50% |

**결과 해석**

- Basic은 동일한 검증 800개에서 Light보다 22개 더 맞혀 2.75%p 높았다. 단일 seed와 한 subset의 관찰 결과이며 반복 실험에 따른 변동은 측정하지 않았다.
- Basic의 전체 Train Accuracy 77.675%와 Validation Accuracy 62.50%에는 15.175%p 차이가 있다. 학습 데이터에 대한 적응이 검증 데이터에 그대로 이어지지는 않는다. 다만 epoch별 Validation Accuracy도 상승했으므로 이 결과만으로 학습이 진행될수록 과적합이 악화됐다고 단정하지 않는다.
- 단위 테스트 통과는 구현의 Shape·Mask·Gradient·Padding 처리 검증이다. 62.50%라는 분류 성능이나 충분한 생성 품질을 보장하는 테스트는 아니다.

### 4.5 Basic 분류 예측 예시와 저장 결과

검증 subset의 처음 5개를 별도 재학습 없이 추론했다.

| 리뷰 | 정답 | Basic 예측 | 일치 |
| --- | --- | --- | --- |
| 개재미없다. 감독의 연출력의 한계 | 부정 | 부정 | O |
| 이제서야 보게된 대 명작 연출미가 정말 훌륭하다!!!!!!!! | 긍정 | 긍정 | O |
| 소주미라클을 만들어라 | 부정 | 부정 | O |
| 귀여운 캐릭터들도 많이 나와서 보러 가야 겠어요.. | 긍정 | 부정 | X |
| 블랙 코미디가 싫어요. | 부정 | 긍정 | X |

예시 5개에서는 3개를 맞혔지만 전체 검증 정확도는 800개로 계산했다. 틀린 두 문장은 긍정 표현이나 부정 표현이 있어도 분류에 실패할 수 있음을 보여 준다. 구체적인 실패 원인은 이 예시만으로 확정하지 않았다.

- 사전 학습 모델: `data/basic_ckpt.pth` (로컬과 Colab에 존재).
- 분류 모델: Colab의 `data/basic_sentiment_ckpt.pth` (9,800,989 bytes).
- 측정 기록: Colab의 `data/basic_sentiment_metrics.json` (1,150 bytes).
- 사전 학습 Checkpoint와 분류 Checkpoint는 Output Head가 다르므로 서로 바꿔 불러오지 않는다. 분류 Checkpoint는 2-class Head로 준비한 모델에 `model_state_dict`를 적용해야 한다.
- Colab의 위 두 분류 파일은 서버 임시 파일이며 저장소에 commit하거나 로컬 백업한 상태는 아니다. 본 보고서에는 확인한 수치와 예시를 보존했다.

### 4.6 결과를 판단하는 기준

- Train Loss가 감소하는지 확인하여 모델이 학습 데이터에 적응하고 있는지 판단한다.
- Validation Loss와 Accuracy를 함께 확인하여 학습 데이터에 대한 적응이 미학습 데이터에서도 성능 향상으로 이어지는지 확인한다.
- Train 성능은 향상되지만 Validation 성능이 하락한다면 과적합 가능성을 검토한다.
- 모델 선택 및 학습 조건 변경에는 Validation Dataset을 사용한다.
- Test Dataset은 최종적으로 선택한 모델의 일반화 성능을 평가하는 데 사용한다.
- Test Dataset을 반복 평가하는 것 자체가 문제가 되는 것은 아니지만 평가 결과를 모델 개선과 선택에 사용하면 독립적인 최종 평가의 목적을 잃게 된다.

---

## 5. 오류와 해결

| 증상 (오류 메시지)                                             | 최소 입력                                                | 실제 tensor 상태·실패한 불변조건                                            | 원인                                    | 수정 후 검증                                                                               |
| ------------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------- |
| `TypeError`                                             | `merges[best_pair] = new_id`                         | 리스트에 Tuple을 인덱스로 전달                                              | 리스트와 딕셔너리의 접근 방식 혼동                   | `append()` 사용으로 수정                                                                    |
| `AssertionError` — `test_merges_match_hand_calculation` | 병합 규칙 3개를 저장하는 경우                                    | 테스트가 요구하는 Pair 목록과 저장된 자료구조 불일치                                  | Pair와 새로운 Token ID를 함께 저장             | Pair만 순서대로 저장하도록 수정                                                                   |
| `ValueError: max() iterable argument is empty`          | 빈 `counts`                                           | 병합할 Pair가 존재하지 않음                                                | 빈 딕셔너리에 `max()` 호출                    | 병합 후보가 없을 경우 종료 조건 추가                                                                 |
| 병합 횟수 불일치 (기대 3회, 실제 7회)                                | 최대 빈도 1                                              | 빈도가 1인 Pair까지 병합됨                                                | 최대 빈도에 대한 종료 조건 누락                    | 최대 빈도 2 미만이면 중단하도록 수정                                                                 |
| `KeyError: b'aaab'`                                     | `token_to_id[b"aaab"]`                               | 새로운 Token의 역방향 Vocabulary 매핑을 조회할 수 없음                           | `token_to_id` 갱신 누락 또는 불일치            | 양방향 Vocabulary 매핑 확인 및 갱신                                                             |
| Tensor 덮어쓰기                                             | 반복문에서 Tensor 대입                                      | 이전 학습 샘플이 유지되지 않음                                                | 리스트에 추가하지 않고 객체를 대체함                  | `append()`로 수정, 코드 검토                                                                 |
| `test_mask_off_sees_future` 실패                          | `causal_mask=False`                                  | Mask가 비활성화되어도 미래 Token을 참조하지 못함                                  | `else`에서 `self.mask`를 전달함             | `None` 전달로 수정, 개별 테스트 재실행 결과 확인 필요                                                    |
| `test_changing_future_does_not_change_past` 실패          | Head 2개 이상, 미래 Token 변경                              | 출력 Shape는 정상이지만 서로 다른 Token의 Context Vector가 섞여 과거 출력의 불변조건을 위반함 | Head 결합 전 `transpose(1, 2)` 누락        | `(B, H, T, D)` → `(B, T, H, D)`로 축 교환 후 `contiguous().view()` 적용, 개별 테스트 재실행 결과 확인 필요 |
| GPTModel 입력 Shape 처리 오류                                 | `seq_len = in_idx.shape`                             | seq_len에 정수가 아닌 전체 Shape가 할당됨                                    | Batch Size와 Sequence Length를 분리하지 않음  | `batch_size, seq_len = in_idx.shape`로 수정, Day 7 Selfcheck 통과                          |
| `IndexError` — Context 범위 선택                            | 입력 길이 4, context_size=32                             | `idx[:, -32]`가 존재하지 않는 단일 위치를 참조                                 | Context 범위를 선택해야 하는데 단일 인덱싱 사용        | `idx[:, -context_size:]`로 수정, Day 7 Selfcheck 통과                                      |
| Classification Head 입력 차원 설정 오류                         | `in_features=["emb_dim"]`                            | Linear의 입력 차원으로 정수가 아닌 리스트 전달                                    | Embedding Dimension 설정값을 가져오는 방식 혼동   | `model.out_head.in_features` 사용으로 수정, Day 8 Selfcheck 통과                              |
| 모든 Token이 Padding인 경우의 인덱스 문제                           | `[0, 0, 0, 0]`, pad_id=0                             | 유효 Token 개수에서 1을 빼면 -1이 되어 첫 번째 위치 선택 조건을 충족하지 못함                | 유효 Token이 없는 경우에 대한 별도 처리 필요          | `clamp(min=0)` 적용, `test_all_pad_sample_uses_first_position` 통과                       |
| `NameError: name 'run_pytest' is not defined`           | Notebook에서 `run_pytest('tests/test_finetune.py')` 실행 | 현재 Kernel에서 run_pytest 이름을 참조할 수 없음                              | 보조 함수 정의 또는 Import가 현재 실행 상태에 존재하지 않음 | `# 단계별 테스트와 selfcheck 실행 helper` 셀을 먼저 실행한 뒤 분류 테스트 통과 확인                                                     |
| `NameError: selfcheck` 또는 `corpus` | Kernel 재시작 후 해당 이름을 사용하는 셀 실행 | 메모리에 함수·데이터가 없음 | 정의 셀 실행 누락 | helper 셀·데이터 준비 셀을 먼저 실행. 저장된 Basic 결과 재사용 시 사전 학습 재실행은 불필요 |
| MPS에서 Kernel 종료 | Smoke `GPTModel(...).to(DEVICE)`와 Shape 검사 | Python traceback 없이 native SIGABRT, MPS linear/strided array 경로 | MPS native 연산에서 충돌한 기록 확인 | CPU에서 동일한 Shape 검사 정상 종료. 원인이 되는 PyTorch 내부 결함의 상세 조건은 미확정 |
| 컴퓨터 메모리 부족 및 강제 종료 | 로컬 Basic 감성 분류 실행 시도 | 사용자가 메모리 부족 알림과 컴퓨터 멈춤 보고 | 정확한 메모리 사용 내역 미보존. 큰 Attention Tensor의 반복 출력이 부담을 늘렸을 가능성 | Colab T4로 이전. 현재 세션에서 `attention_practice.print`만 비활성화하고 3 epoch 및 검증 800개 평가 완료. 소스 파일의 계산은 변경하지 않음 |
| Colab에서 `data/...` 파일 없음 | `Path('data/basic_ckpt.pth').exists()` 등 | 필요한 네 파일 모두 `False` | 로컬 VS Code 파일과 Colab 파일시스템은 별개 | 모델·vocabulary·감성 train/val 파일을 업로드해 `/content/mini-gpt-lab/data`에 배치. 네 파일 `True` 확인 |
| Colab의 `NotImplementedError: FeedForward.__init__...` | `GPTModel(BASIC_CONFIG)` | `self.layers` 정의 대신 예외 발생 | Colab이 구현 전 `main` 브랜치 소스를 사용 | `git fetch origin` 후 `git switch ym/dev`, 관련 모듈을 의존 순서대로 reload. 모델·분류 테스트 32개 통과 후 Basic 검증 62.50% 확인 |

---

## 6. 참고와 AI 사용

| 출처 (교재 / HINTS.md 단계 / 동료 / AI) | 질문·참고 내용 | 먼저 시도한 것 | 직접 검증한 방법 |
|---|---|---|---|
| 교재 / AI-ChatGPT | **개념 학습:** 자기지도학습, Embedding, Attention, Transformer, Loss, Fine-tuning의 동작 원리 | 교재를 읽고 이해한 내용을 스스로 설명한 뒤 이해하지 못하거나 잘못 이해한 부분에 대해 질문 | 작은 입력값을 이용한 손계산, 행렬곱 및 Tensor Shape 비교 |
| AI-ChatGPT | **코드 구현:** BPE 자료구조, Sliding Window, Tensor 연산, Head 분리·결합, 마지막 유효 Token 추출 | TODO 요구사항을 분석하고 직접 구현을 시도한 뒤 막힌 부분에 대한 단계별 힌트 요청 | 제안받은 연산의 역할을 이해한 후 코드에 적용하고 단위 테스트 실행 |
| AI-ChatGPT | **디버깅:** BPE 병합 오류, Tensor 덮어쓰기, Causal Mask 처리, Head 결합 오류, IndexError | 오류 메시지와 실패한 테스트를 확인하고 원인 파악 시도 | 오류 발생 조건과 Tensor의 대응 관계를 확인하고 코드 수정 및 테스트 수행 |
| 과제 명세 / AI-ChatGPT | **구현 검증:** Tensor Shape, Causality, Gradient 전달, Freeze 범위, All-pad 예외 처리 | 구현 결과가 충족해야 하는 조건과 예상 출력값 확인 | 손계산 결과와 단위 테스트 비교, Day별 Selfcheck 및 Trace 확인 |
| AI-ChatGPT | **기술 선택 및 심화 학습:** Head-only와 선택적 Fine-tuning의 차이, LoRA·DoRA·TurboQuant 적용 필요성 | 현재 모델의 구조와 학습 범위를 기준으로 기술 도입 목적에 대해 고민 | 구현 복잡도와 이론적 연산·메모리 비용 비교. 실제 성능 비교 실험은 미수행 |
| AI-Codex | **실행·결과 정리:** 커널 상태, CPU 전환, Colab 파일·브랜치 확인, Basic 감성 분류 실행과 REPORT 기록 | 로컬에서 Smoke·Light·Basic 사전 학습과 검증을 실행하고 오류·결과를 공유 | Colab 모델·분류 테스트 32개 통과, Basic 4,000개 학습·800개 전체 검증, 생성·예측 예시 추론, 로컬 전체 테스트 84개 통과. 새 브랜치에서 확인된 수치와 한계를 기록 |

### AI 활용 방식

- **개념 학습:** 스스로 이해한 내용을 설명하고 질의응답을 통해 잘못 이해한 개념을 교정했다.
- **코드 구현:** 전체 구현 코드를 요청하기보다 직접 구현을 시도하고 막힌 부분에 대한 단계별 힌트를 활용했다.
- **디버깅 및 검증:** 오류의 원인을 파악하고 손계산, Tensor Shape 확인, 단위 테스트를 통해 수정한 내용을 검증하고자 했다.
- **기술 선택:** 기술의 도입 자체를 목적으로 삼기보다 현재 모델에서 해결해야 할 문제와 실제 적용 필요성을 고민했다.

---

## 7. 회고

### 이해한 개념

처음에는 LLM이 어떻게 문맥을 이해하고 학습하는지 추상적으로만 알고 있었다. 직접 구현하면서 자연어가 수치화되고, Token 간의 관계를 통해 문맥 표현이 생성되며, 예측 결과와 정답의 차이를 바탕으로 가중치가 업데이트되는 전체 흐름을 이해할 수 있었다. 
특히 Tensor의 Shape가 일치한다고 해서 올바른 연산이 이루어진 것은 아니었다. 각 차원이 무엇을 의미하고, 데이터가 어떻게 대응되며, 해당 연산이 왜 필요한지 이해하는 것이 단순히 코드를 구현하는 것보다 중요하다는 것을 배웠다.

### 구현 과정에서 어려웠던 부분

개념을 이해하는 것과 이를 직접 코드로 구현하는 것은 달랐다.

특히 `last_token_logits()`의 경우 마지막 유효 Token을 사용해야 하는 이유는 이해했지만 실제 코드에서 어디부터 접근해야 하는지 막막했다.

처음에는 필요한 PyTorch 함수와 문법부터 생각했다. 그러나 유효 Token을 찾고, 개수를 세고, 인덱스를 계산하고, 해당 위치의 값을 추출하는 순서로 문제를 나누어 생각하니 구현 과정을 연결할 수 있었다.

앞으로는 코드의 문법부터 고민하기보다 필요한 입력과 출력, 중간 연산, 유지해야 하는 불변조건을 먼저 생각하는 것이 중요하다고 느꼈다.

### 기술 선택에 대한 고민

감성 분류 구현 과정에서 최소 한 개의 Transformer Block을 반드시 Unfreeze해야 하는지에 대한 의문이 생겼다.

처음에는 감성 분류에 특화된 학습을 수행하기 위해 마지막 Block을 반드시 학습해야 한다고 생각했다.

하지만 Backbone이 생성하는 문맥 표현과 Classification Head가 해당 표현을 분류하는 역할을 구분하면서 모든 Transformer Block을 학습해야 하는 것은 아니라는 것을 이해했다.

Head-only 방식으로도 충분한 분류 성능을 확보할 수 있다면 굳이 학습 범위를 확대할 필요가 없다.

이러한 고민을 바탕으로 LoRA, DoRA, TurboQuant를 프로젝트의 차별화 기술로 적용하는 방향도 고려했다.

그런데 기술을 도입하기 전에 먼저 생각해야 할 문제가 있었다.

현재 모델에서 실제로 학습 시간이 오래 걸렸는가? 메모리 사용량이 문제가 되었는가? 마지막 Transformer Block을 학습하는 것이 정말 필요한가?

현재까지는 이에 대한 충분한 실험 결과가 없다.

최신 기술을 구현한다는 것 자체가 프로젝트의 개선으로 이어지는 것은 아니다. 먼저 기존 모델의 성능과 학습 비용을 측정하고 문제가 되는 지점을 확인한 뒤, 이를 해결할 수 있는 기술을 선택하는 것이 더 적절하다고 판단했다.

---

## 8. Full Fine-tuning · LoRA · DoRA 비교 검증

7장의 "기술 선택에 대한 고민"에서 남긴 질문을 실험으로 확인한 기록이다. 1~7장의 기존 기록과 수치는 수정하지 않았고, 4.4의 Day 8 조건을 기준으로 삼았다.

### 8.1 비교 대상과 검증 질문

| 학습 방식 | 학습 대상 (모든 방식에서 분류 Head와 final_norm 학습) | 검증 질문 |
| --- | --- | --- |
| `head_only` | Head + final_norm | 사전 학습한 문맥 표현만으로 분류가 가능한가? |
| `day8` (Partial) | + 마지막 TransformerBlock 전체 | 4.4의 기존 방식. 비교 기준 |
| `full` | 모델 전체 (Embedding 포함) | 전체 가중치를 학습하면 얼마나 좋아지는가? |
| `lora` (`all` / `last`) | + `W_query`, `W_value`의 A, B | 적은 파라미터로 성능을 유지할 수 있는가? |
| `dora` (`all` / `last`) | + `W_query`, `W_value`의 A, B, m | 크기와 방향을 분리하면 LoRA보다 나아지는가? |

`all`은 모든 Block, `last`는 마지막 Block에만 Adapter를 적용한다. 별도 표기가 없으면 Rank 4, α = 8 (α / r = 2)이다.

### 8.2 구현 요약

`attention.py`, `model.py`, `finetune.py`는 수정하지 않았다. `MultiHeadAttention`의 `W_query`, `W_value` 속성을 Adapter로 교체해 적용한다.

| 파일 | 구현 내용 |
| --- | --- |
| `src/adapters/lora.py` | `LoRALinear`: 기존 Linear 동결, A `(r, in)` kaiming 초기화, B `(out, r)` 0 초기화, 출력 `base(x) + (α/r)·x Aᵀ Bᵀ` |
| `src/adapters/dora.py` | `DoRALinear`: m을 기존 가중치의 행별 L2 norm으로 초기화, `m · (W + (α/r)BA) / ‖W + (α/r)BA‖` (행 기준), `detach_norm` 옵션 |
| `src/adapters/inject.py` | `inject_adapters`, `prepare_model(mode, blocks, rank, alpha, head_seed)`, `count_trainable`, `trainable_state_dict` |
| `experiments/peft_benchmark.py` | 4.4 조건으로 학습·평가하고 실행마다 json 기록 |
| `experiments/memory_profile.py` | PyTorch 메모리 프로파일러로 학습 step의 peak 메모리를 범주별로 측정 |
| `experiments/plot_results.py` | 결과 집계 표와 그래프 생성 |

`prepare_model`의 처리 순서는 전체 동결 → Head 교체(`torch.manual_seed(head_seed)` 후 생성) → final_norm 해제 → mode별 해제 또는 Adapter 주입이다. Adapter를 동결보다 먼저 주입하면 A, B, m도 동결되므로 순서를 테스트로 고정했다.

B를 0으로, DoRA의 m을 기존 행 norm으로 초기화하므로 주입 직후의 출력은 기존 모델과 같다.

### 8.3 테스트 검증 결과

| 테스트 파일 | 테스트 수 | 검증 내용 | 결과 |
| --- | ---: | --- | --- |
| `tests/test_adapters.py` `TestAdapterLinear` | 14 | LoRA·DoRA 각각: 초기 출력 일치(bias 유무), 기존 가중치 동결, 학습 파라미터 수, A·B shape과 B=0 초기화, gradient가 Adapter에만 전달, forward와 `effective_weight` 일치 | PASS |
| `tests/test_adapters.py` `TestLoRAScaling` | 1 | 출력 = `base(x) + (α/r)·x Aᵀ Bᵀ` | PASS |
| `tests/test_adapters.py` `TestInject` | 12 | GPTModel 전체 주입 후 logits 일치, `all`/`last` 주입 범위, 중복 주입 오류, 동결 후 주입으로 학습 대상 확인, Adapter만으로 loss 감소 | PASS |
| `tests/test_adapters.py` `TestPrepareModelModes` | 6 | `mode="day8"`과 기존 `prepare_for_classification`의 학습 대상·출력 일치, head_only·full 학습 범위, 모든 mode에서 Head 초기값 동일, 잘못된 입력 오류, `trainable_state_dict` 크기 | PASS |
| `tests/test_dora.py` | 6 | m이 행별 L2 norm으로 초기화, B가 바뀌어도 적용 가중치의 행 norm = m, m을 바꾸면 방향 유지·크기만 변화, m gradient, `detach_norm`의 forward 동일·gradient 차이 | PASS |
| `tests/test_peft_benchmark.py` | 1 | benchmark 학습 루프가 `train_classifier_simple`과 같은 loss·가중치를 만드는지 (RNG 소비 순서 포함) | PASS |

실행 결과 (2026-12-09, 로컬 CPU):

```text
pytest tests/test_adapters.py tests/test_dora.py tests/test_peft_benchmark.py -q
40 passed in 2.97s

pytest tests/ -q
124 passed in 3.29s

python -B tools/selfcheck.py --all
=> 124 passed in 3.50s
```

- 기존 Day 2~8 테스트 84개는 PEFT 코드를 추가한 뒤에도 모두 통과했다 (84 + 40 = 124).
- 테스트는 Adapter 구현의 초기화·동결·gradient·주입 범위를 검증한다. 분류 성능을 보장하지는 않는다.

### 8.4 실험 조건

| 항목 | 값 |
| --- | --- |
| 사전 학습 Checkpoint | `data/light_ckpt.pth`, `data/basic_ckpt.pth` (4.2의 Checkpoint) |
| 데이터 | `nsmc_sentiment_train.jsonl` 처음 4,000개 / `val` 처음 800개 / `test` 처음 800개 |
| max_length | 각 모델의 context_length (Light 64, Basic 128) |
| 학습 | AdamW, lr `5e-4`, weight decay 0.1, batch 16(평가 64), 3 epoch, `drop_last=True` |
| 중간 평가 | `eval_freq=50`, `eval_iter=5` (4.4와 동일) |
| 최종 평가 | train 4,000 / val 800 / test 800 전체 (`num_batches=None`) |
| Seed | 123, 124, 125 (Head 초기화 seed). 결과는 평균 ± 표준편차 |
| 실행 환경 | 로컬 CPU (macOS 14.8.9, torch 2.15.0, float32) |
| 시간 측정 | `zero_grad`~`optimizer.step` 구간만 측정, 처음 5 step 제외 평균. 평가 시간 제외 |

**seed를 123부터 사용한 이유**

4.4의 노트북은 `set_seed(42)`를 호출한 뒤 `prepare_for_classification` 안에서 `torch.manual_seed(123)`을 다시 호출한다. Head 초기화와 이후 DataLoader shuffle을 실제로 결정한 seed는 123이다. 따라서 seed 123의 `day8` 실행이 4.4 기록의 재현 실험이 된다.

### 8.5 Day 8 재현 확인

| 항목 | 4.4 기록 | 이번 실행 (`day8`, seed 123) |
| --- | --- | --- |
| Light 검증 800개 Accuracy | 59.75% (478/800), 로컬 CPU | **59.75% (478/800)**, 로컬 CPU |
| Light epoch별 관찰 Accuracy (train / val) | 68.75/54.69, 72.50/55.62, 76.25/58.75 | 동일 |
| Light 첫 → 마지막 기록 Loss (train / val) | 0.754 → 0.499 / 0.795 → 0.691 | 동일 |
| Basic 검증 800개 Accuracy | 62.50% (500/800), Colab T4 GPU | 61.00% (488/800), 로컬 CPU |

- Light는 같은 장치에서 4.4의 기록과 자릿수까지 같은 결과를 재현했다. 새 benchmark가 4.4와 같은 조건으로 동작한다는 근거로 사용한다.
- Basic은 실행 장치가 달라(GPU → CPU) 12개 차이가 났다. 부동소수점 연산 순서 차이로 보이지만 원인을 별도로 확인하지는 않았다. 8.6의 Basic 비교는 모두 같은 CPU에서 실행했다.

### 8.6 비교 결과

#### 분류 정확도 (seed 3개 평균 ± 표준편차)

**Light** (분류 모델 532,482 parameters)

| 학습 방식 | 학습 parameter | 비율 | Train Acc (%) | Val Acc (%) | Test Acc (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| head_only | 514 | 0.10% | 58.61 ± 1.04 | 56.83 ± 2.01 | 55.83 ± 1.37 |
| day8 | 198,402 | 37.26% | 77.36 ± 0.19 | 61.67 ± 1.73 | 62.42 ± 1.21 |
| full | 532,482 | 100% | 81.02 ± 0.46 | **63.96 ± 0.97** | **66.25 ± 1.27** |
| lora-all | 4,610 | 0.87% | 62.70 ± 0.22 | 58.58 ± 0.81 | 59.42 ± 0.51 |
| lora-last | 2,562 | 0.48% | 59.74 ± 1.38 | 56.92 ± 1.25 | 56.00 ± 0.13 |
| dora-all | 5,122 | 0.96% | 62.24 ± 0.47 | 58.17 ± 1.19 | 58.50 ± 0.63 |
| dora-last | 2,818 | 0.53% | 59.77 ± 1.42 | 56.75 ± 1.32 | 55.71 ± 0.40 |

**Basic** (분류 모델 2,378,498 parameters)

| 학습 방식 | 학습 parameter | 비율 | Train Acc (%) | Val Acc (%) | Test Acc (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| head_only | 770 | 0.03% | 58.13 ± 0.79 | 55.96 ± 2.77 | 54.79 ± 2.53 |
| day8 | 445,058 | 18.71% | 76.38 ± 1.23 | 60.67 ± 0.38 | 62.12 ± 0.70 |
| full | 2,378,498 | 100% | 86.67 ± 1.79 | **65.00 ± 0.94** | **66.42 ± 0.69** |
| lora-all | 13,058 | 0.55% | 66.28 ± 0.41 | 59.33 ± 0.26 | 60.58 ± 1.16 |
| lora-last | 3,842 | 0.16% | 61.22 ± 0.40 | 57.42 ± 0.75 | 57.33 ± 0.44 |
| dora-all | 14,594 | 0.61% | 66.25 ± 0.52 | 59.04 ± 0.31 | 60.29 ± 1.42 |
| dora-last | 4,226 | 0.18% | 61.06 ± 0.29 | 57.42 ± 0.36 | 57.38 ± 0.99 |

- 비율은 Adapter를 제외한 분류 모델 전체 parameter 수(= full의 학습 parameter 수) 대비 값이다.
- 두 규모 모두 정확도는 full > day8 > lora-all ≈ dora-all > lora-last ≈ dora-last ≈ head_only 순이었다.
- full과 lora-all의 검증 정확도 차이는 Light 5.38%p, Basic 5.67%p로 seed 간 표준편차(1%p 내외)보다 컸다.
- dora와 lora의 차이(Light 0.41%p, Basic 0.29%p)는 표준편차 범위 안이었다.
- Train Accuracy도 lora-all(62.70%, 66.28%)이 full(81.02%, 86.67%)보다 크게 낮았다. LoRA의 낮은 검증 정확도는 학습 데이터에 대한 적합 자체가 부족한 상태에서 나타났다. 원인이 Rank, 적용 대상(Q·V), 학습률 중 무엇인지는 이 실험만으로 구분하지 않는다.

#### 학습 시간 (step 평균, seed 3개)

| 학습 방식 | Light Step (ms) | Light 학습 시간 (s) | Basic Step (ms) | Basic 학습 시간 (s) |
| --- | ---: | ---: | ---: | ---: |
| head_only | 20.3 ± 0.2 | 15.2 | 110.1 ± 2.4 | 82.6 |
| day8 | 30.3 ± 0.8 | 22.8 | 136.9 ± 1.2 | 102.7 |
| full | 42.5 ± 1.7 | 31.9 | 187.2 ± 9.1 | 140.4 |
| lora-all | 38.8 ± 2.0 | 29.1 | 173.9 ± 1.6 | 130.4 |
| lora-last | 29.6 ± 0.9 | 22.2 | 140.8 ± 1.6 | 105.6 |
| dora-all | 42.5 ± 2.3 | 31.9 | 184.7 ± 2.6 | 138.6 |
| dora-last | 35.1 ± 0.6 | 26.4 | 148.7 ± 2.0 | 111.5 |

- 학습 시간은 3 epoch(750 step)의 step 시간 합이다. 평가, 데이터 준비, Checkpoint 로드 시간은 포함하지 않는다.
- full 대비 lora-all은 Light 8.7%, Basic 7.1% 짧았다. dora-all은 Light 0%, Basic 1.3% 짧았다.
- lora-all은 학습 parameter가 수십 배 많은 day8보다 느렸다.
- Basic full seed 123 실행 중 같은 CPU에서 그래프 생성 작업이 함께 실행됐다. Basic full의 표준편차(9.1ms)가 다른 설정보다 큰 것은 이 영향일 수 있다.

#### Peak Memory (학습 step, batch 16)

`experiments/memory_profile.py`로 별도 측정했다. AdamW state가 생긴 뒤를 포함하도록 3 step을 실행하고, 전체 할당량이 가장 큰 시점의 메모리를 범주별로 나눴다.

| 학습 방식 | Light Peak (MB) | Basic Peak (MB) | Basic 가중치 | Basic Optimizer State | Basic Gradient | Basic Activation 등 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| head_only | 12.61 | 49.95 | 9.07 | 0.01 | 0.00 | 40.87 |
| day8 | 26.84 | 91.32 | 9.07 | 3.40 | 0.57 | 78.28 |
| full | 50.91 | 317.68 | 9.07 | 18.15 | 0.57 | 289.89 |
| lora-all | 38.71 | 251.36 | 9.12 | 0.10 | 0.00 | 242.14 |
| lora-last | 22.64 | 79.97 | 9.08 | 0.03 | 0.00 | 70.86 |
| dora-all | 39.28 | 254.22 | 9.13 | 0.11 | 0.00 | 244.98 |
| dora-last | 22.86 | 80.47 | 9.09 | 0.03 | 0.00 | 71.35 |

- Activation 등: ACTIVATION, TEMPORARY, INPUT, AUTOGRAD_DETAIL, 분류되지 않은 메모리의 합이다. DoRA는 프로파일러가 Activation을 분류하지 못해 대부분이 미분류로 잡혔으므로 합쳐서 표기했다.
- Gradient는 peak 시점의 값이다. peak가 역전파 초반에 나타나 Gradient가 아직 모두 할당되지 않은 시점일 수 있다.
- full 대비 peak 메모리 감소율: lora-all 24.0%(Light) / 20.9%(Basic), dora-all 22.8% / 20.0%, day8 47.3% / 71.3%.
- Basic full의 Optimizer State(18.15MB)는 학습 parameter 2,378,498 × 8 byte와 일치한다. peak의 약 91%는 가중치·Optimizer State·Gradient 외의 메모리(Activation 등)였다.

#### 학습 파라미터 저장 크기 (`trainable_state_dict`)

| 학습 방식 | Light | Basic |
| --- | ---: | ---: |
| full | 2,089.3 KB | 9,308.0 KB |
| day8 | 780.3 KB | 1,743.8 KB |
| lora-all | 21.9 KB | 57.1 KB |
| dora-all | 25.0 KB | 65.2 KB |

학습한 parameter만 저장하면 lora-all은 full의 약 1/95(Light), 1/163(Basic) 크기다. 측정한 지표 중 LoRA·DoRA가 full보다 크게 앞선 항목은 저장 크기였다.

### 8.7 추가 검증: Rank

Light, 모든 Block의 Q·V 적용, α / r = 2 고정, seed 3개.

| Rank | LoRA 학습 parameter | LoRA Val Acc (%) | DoRA 학습 parameter | DoRA Val Acc (%) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,538 | 57.17 ± 0.95 | 2,050 | 57.08 ± 0.88 |
| 2 | 2,562 | 56.88 ± 0.82 | 3,074 | 56.71 ± 0.71 |
| 4 | 4,610 | 58.58 ± 0.81 | 5,122 | 58.17 ± 1.19 |
| 8 | 8,706 | 58.38 ± 1.35 | 9,218 | 58.25 ± 1.54 |

- Rank 1~8 사이의 검증 정확도는 56.7~58.6%였고, full(63.96%)과의 차이는 줄지 않았다.
- Rank 1·2, 8 실행은 같은 CPU에서 다른 측정 작업과 동시에 실행된 구간이 있어 step 시간은 비교에 사용하지 않는다. 정확도만 사용한다.

### 8.8 측정 범위와 한계

- **학습률**: 모든 방식에 day8 기준 lr `5e-4`를 사용했다. LoRA·DoRA에 더 큰 학습률을 적용하는 실험은 하지 않았다.
- **적용 대상**: Adapter는 Q·V에만 적용했다. Key, out_proj, FeedForward 적용은 실험하지 않았다.
- **평가 크기**: 검증·테스트 각 800개의 부분 집합이다. 정확도 60% 근처에서 표준오차는 약 1.7%p다. NSMC 전체 테스트셋 정확도가 아니다.
- **실행 환경**: 시간과 메모리는 로컬 CPU 기준이다. GPU에서는 병렬 처리와 메모리 할당 방식이 달라 절대값과 비율이 다를 수 있다.
- **메모리 측정 방식**: `torch.profiler._memory_profiler`는 PyTorch 비공개 API다. 무작위 입력 batch 16개로 3 step만 측정했다.
- **Weight decay**: DoRA의 m에도 weight decay 0.1이 적용된다. m을 제외하는 설정은 비교하지 않았다.
- **MPS 사용 불가**: 이 PC(macOS 14.8.9)에서 torch 2.15.0의 MPS 장치는 Smoke 모델에서도 `-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`로 종료됐다. 메모리 부족이 아니라 OS와 PyTorch 버전의 호환 문제로 보이며, 모든 실험을 CPU로 실행했다.
- **디버그 출력**: `src/attention_practice.py`의 `scaled_dot_product_attention`에 `print(masked)`, `print(attn_weights)`가 남아 있다. benchmark와 메모리 측정 스크립트에서는 소스를 수정하지 않고 실행 중에만 출력을 비활성화했다. 4.4의 노트북 실행 시간에는 이 출력 시간이 포함되어 있다.

결과 원본(json), 집계 표, 그래프는 `experiments/results/`에 있다.
