## Day 8 - 감성 분류 Head와 Fine-tuning

### 1. 오늘 직접 구현한 것

**prepare_for_classification()**

- 기존 모델의 모든 파라미터를 동결함.
- 기존 out_head의 in_features를 통해 특징 차원 C를 가져옴.
- Output Head를 긍정·부정 분류를 위한 Linear(C,2)로 교체함.
- 마지막 TransformerBlock과 Final LayerNorm의 동결을 해제함.
- 변경된 모델을 반환함.

**last_token_logits()**

- 모델의 Forward를 통해 전체 토큰 위치의 Logits를 계산함.
- Padding Mask를 생성하고 각 문장의 유효 토큰 개수를 계산함.
- 마지막 non-pad token의 인덱스를 구함.
- clamp(min=0)을 통해 모든 토큰이 Padding인 경우를 처리함.
- Advanced Indexing을 통해 각 문장의 마지막 유효 토큰 위치에 해당하는 Logits를 반환함.

### 2. 오늘 확인한 Shape와 수식

#### 전체 Forward 흐름

| 단계 | Shape |
|---|---|
| Input Token IDs | (B,T) |
| Token Embedding | (B,T,C) |
| Position Embedding | (T,C) |
| Embedding 덧셈 | (B,T,C) |
| TransformerBlocks | (B,T,C) |
| Final LayerNorm | (B,T,C) |
| Classification Head | (B,T,2) |
| 마지막 유효 토큰 인덱스 | (B,) |
| last_token_logits | (B,2) |
| Target Label | (B,) |
| Cross Entropy Loss | Scalar |

#### Output Head의 Linear 연산

$$
(B,T,C)\times(C,2)\rightarrow(B,T,2)
$$

C개의 특징값을 모두 활용하여 긍정과 부정에 대한 두 개의 Logits를 계산함.

이후 마지막 non-pad token 위치를 선택함.

$$
(B,T,2)\rightarrow(B,2)
$$

Output Head는 특징 차원 C를 변환하는 행렬곱 연산이고, last_token_logits는 T 차원에서 필요한 위치를 선택하는 인덱싱 연산임.

#### 파라미터 학습 범위

| 계층 | Forward | 가중치 갱신 |
|---|---|---|
| Token Embedding | O | X |
| Position Embedding | O | X |
| 이전 TransformerBlocks | O | X |
| 마지막 TransformerBlock | O | O |
| Final LayerNorm | O | O |
| 새로운 Output Head | O | O |

#### 유지되어야 하는 조건

- Backbone 내부의 특징 차원 C는 유지되어야 함.
- 동결된 파라미터의 가중치는 갱신되지 않아야 함.
- 마지막 TransformerBlock, Final LayerNorm, Output Head만 학습 가능해야 함.
- 각 문장의 마지막 non-pad 위치를 개별적으로 선택해야 함.
- 평가 모드에서 Right Padding 길이가 달라져도 동일한 문장의 분류 결과는 유지되어야 함.
- 모든 토큰이 Padding인 경우 위치 0을 사용해야 함.
- 입력 길이는 Backbone의 context_length를 초과하지 않아야 함.

### 3. 막힌 지점과 해결 과정

#### 3-1. 은닉 표현과 Output Head의 관계

처음에는 Output Head만 학습하면 기존 모델에서 계산한 토큰의 확률값을 이용해 감성을 분류한다고 생각했음.

하지만 Output Head에 전달되는 값은 확률이 아니라 문맥 정보가 반영된 은닉 표현임.

또한 감성 분류 Head는 기존 특징값 중 2개를 선택하는 것이 아니라, C개의 특징값을 모두 활용하여 긍정·부정에 대한 점수를 계산하는 것임을 확인함.

#### 3-2. 파라미터 동결과 Fine-tuning

처음에는 기존 파라미터를 동결하는 이유를 단순히 학습 속도를 높이기 위한 것으로 생각했음.

하지만 기존에 학습한 문맥 표현 능력을 유지하면서 새로운 작업에 필요한 부분만 조정하는 것이 주된 목적임.

Output Head만 학습하는 경우와 마지막 TransformerBlock까지 학습하는 경우를 개념적으로 비교해 보며, 분류 방법만 변경하는 것과 특징 표현 자체를 변경하는 것의 차이를 이해함. (두 경우의 정확도를 실제로 비교하는 실험은 하지 않음)

#### 3-3. 감성 분류 학습과 기존 언어 생성 능력

마지막 TransformerBlock까지 감성 분류를 위해 학습하면 기존에 다음 토큰을 예측하던 결과도 달라질 수 있는지 궁금했음.

Backbone의 가중치가 변경되면 동일한 입력에 대한 은닉 표현도 달라질 수 있으므로 기존 언어 모델 Head를 다시 연결하더라도 다음 토큰 예측 결과가 달라질 수 있음.

다만 감성 분류의 목적은 긍정적인 문장을 생성하는 것이 아니라 문장의 긍정·부정을 구분하는 것임.

#### 3-4. 마지막 토큰 선택과 Greedy Decoding

Day 7에서도 마지막 토큰 위치의 Logits를 사용했기 때문에 처음에는 last_token_logits도 Greedy Decoding과 유사한 연산이라고 생각했음.

하지만 마지막 토큰 위치를 선택하는 것과 해당 위치에서 가장 높은 점수의 토큰을 선택하는 것은 서로 다른 연산임.

Day 8에서는 각 문장의 마지막 non-pad 위치를 찾아 해당 위치의 두 분류 Logits를 모두 가져오는 것임을 확인함.

### 4. 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
|---|---|---|
| 과제 명세 및 finetune.py 주석 | 구현 범위와 학습 대상 계층 | 두 TODO 함수 구현 |
| finetune.py | Padding과 감성 분류 Loss | Dataset 및 Loss 함수의 흐름 확인 |
| AI | Backbone과 Output Head의 역할 | Day 7과 Day 8의 Shape 비교 |
| AI | 파라미터 동결과 Fine-tuning | Head만 학습하는 경우와 개념적으로 비교, 학습 parameter 수 계산 |
| AI | 은닉 표현과 Logits의 차이 | 작은 행렬을 이용한 Linear 연산 |
| AI | 마지막 non-pad 위치 선택 | 작은 입력을 이용한 인덱스 계산 |
| AI | 감성 분류와 기존 언어 생성 능력 | 학습 목적과 가중치 갱신 방향 비교 |


### 5. 코드 없이 답할 질문들

**핵심 질문: 다음 token을 예측하는 backbone을 문장 분류에 어떻게 재사용하는가?**

- 다음 토큰을 예측하기 위해서는 앞선 토큰들의 관계와 문맥을 파악해야 하므로, 사전 학습에서 얻은 문맥 표현 능력을 감성 분류에도 활용할 수 있음.
- Output Head를 Linear(C,V)에서 Linear(C,2)로 교체하여 긍정·부정에 대한 Logits를 계산함.
- 마지막 non-pad token의 Logits를 실제 감성 Label과 비교하여 Loss를 계산함.
- 마지막 TransformerBlock, Final LayerNorm, 새로운 Output Head만 학습하여 감성 분류에 적합하도록 조정함.

사전 학습에서 얻은 능력을 다른 작업에 재사용하는 방식을 전이 학습(Transfer Learning)이라고 함.

**1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?**

- Causal Attention에서는 자기 자신과 이전 토큰만 참조할 수 있으므로 마지막 유효 토큰은 문장 전체의 문맥을 참조할 수 있음.
- 문장마다 Padding 길이가 다르기 때문에 단순히 마지막 위치가 아닌 마지막 non-pad 위치를 선택해야 함.
- 마지막 토큰 자체의 감성이 아니라 해당 위치의 문맥 표현을 이용해 문장 전체의 감성을 분류함.

**2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?**

- 사전 학습에서 얻은 문맥 표현 능력을 최대한 유지하면서 학습 비용을 줄이기 위해서임.
- Output Head만 학습하면 기존 은닉 표현을 어떻게 분류할지만 학습함.
- 마지막 TransformerBlock과 Final LayerNorm까지 학습하면 은닉 표현 자체를 감성 분류에 적합하게 변경할 수 있음.
- 동결된 계층도 Forward 연산은 수행하지만 해당 파라미터의 기울기를 계산하지 않고 가중치도 갱신하지 않음.

**3. 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?**

두 방식 모두 Cross Entropy를 사용하지만 예측 대상과 학습 목적이 다름.

| 구분 | 사전 학습 | 감성 분류 |
|---|---|---|
| 목적 | 다음 토큰 예측 | 문장 감성 분류 |
| Head 출력 | (B,T,V) | (B,T,2) |
| Loss 입력 | (B*T,V) | (B,2) |
| Target | (B*T,) | (B,) |
| 정답 | 다음 토큰 ID | 감성 Label |

- 사전 학습에서는 모든 토큰 위치의 예측 결과를 정답과 비교함.
- 감성 분류에서는 마지막 유효 토큰 위치의 Logits만 정답과 비교함.
- 감성 분류에서는 문장마다 하나의 예측 결과를 사용하므로 B와 T를 합치는 Flatten 과정이 필요하지 않음.

**4. Backbone과 Output Head는 각각 어떤 역할을 하며, Head를 교체하면 무엇이 달라지는가?**

- Backbone은 문맥 정보가 반영된 은닉 표현 (B,T,C)를 생성함. 확률이나 Logits가 아님.
- Output Head는 해당 특징값을 이용해 작업 목적에 맞는 Logits를 계산함.
- 감성 분류에서는 C개의 특징값 중 2개를 선택하는 것이 아니라 모든 특징값을 활용해 긍정·부정에 대한 두 개의 점수를 계산함.

```
Backbone          (B,T,C)
    ↓ Linear(C,2)
Output Head       (B,T,2)
    ↓ 마지막 non-pad 위치 선택
분류 Logits        (B,2)
```

새로운 Head의 가중치는 아직 학습되지 않았으므로 추가 학습이 필요함.

**5. 기존 파라미터를 먼저 동결하고 Output Head를 교체하는 이유는 무엇인가?**

- 새롭게 생성한 Linear는 기본적으로 requires_grad=True이기 때문임.
- Head를 먼저 교체하고 모든 파라미터를 동결하면 새로운 Head까지 동결됨.
- 따라서 기존 파라미터를 먼저 동결하고 Head를 교체한 뒤, 마지막 TransformerBlock과 Final LayerNorm의 동결을 해제함.

**6. 마지막 non-pad token의 Logits는 어떻게 선택하며, Greedy Decoding과 무엇이 다른가?**

입력 예시:

```
Input:
[15, 23, 41, 0, 0]
[34, 72,  0, 0, 0]
[ 0,  0,  0, 0, 0]

유효 토큰 개수: [3, 2, 0]
인덱스 계산:    [2, 1, -1]
clamp(min=0):  [2, 1, 0]
Batch 인덱스:  [0, 1, 2]
```

- Right Padding을 전제로 Padding Mask에서 유효 토큰 개수를 구하고 1을 빼 마지막 인덱스를 계산함.
- 모든 토큰이 Padding이면 과제의 규칙에 따라 위치 0을 사용함.
- Advanced Indexing을 사용하여 각 Batch의 마지막 유효 토큰 위치에 해당하는 Logits를 선택함.
- 최종 Shape는 (B,T,2)에서 (B,2)로 변함.
- 마지막 non-pad 위치를 선택하면 평가 모드에서 동일한 문장의 Right Padding 길이가 달라지더라도 분류 결과를 유지할 수 있음.

Greedy Decoding은 마지막 위치에서 가장 높은 점수의 다음 토큰 ID를 선택하고 입력에 추가하지만, last_token_logits는 마지막 유효 위치의 두 Logits를 모두 가져오는 연산임.

**7. 감성 분류를 위해 Backbone을 학습하면 기존 다음 토큰 예측 능력도 달라질 수 있는가?**

- Backbone의 가중치가 변경되면 동일한 입력에 대한 은닉 표현도 달라질 수 있음.
- 따라서 기존 언어 모델 Head를 다시 연결하더라도 다음 토큰 예측 결과가 달라질 수 있음.
- 반대로 Output Head만 학습하고 Backbone을 동결했다면 기존 언어 모델 Head를 다시 연결했을 때 동일한 평가 조건에서 기존 다음 토큰 예측 결과를 유지할 수 있음.
- 감성 분류의 목적은 긍정적인 단어를 생성하는 것이 아니라 문장의 긍정·부정을 판단하는 것임.
- 기존 언어 생성 능력이 저하될 가능성도 있으며, 이는 Catastrophic Forgetting(파국적 망각)과 관련이 있음.
- 이번 과제에서는 Output Head 자체를 교체하므로 교체된 상태에서는 다음 토큰을 생성할 수 없음.

### 6. 노트북 실행 결과

gpt-lab.ipynb에서 사전 학습한 backbone으로 감성 분류를 실행한 결과임. 정확도는 평가마다 앞쪽 5 batch(train 80문장, val 320문장)로 계산함.

| Backbone | 학습 parameter / 전체 | 데이터 | Epoch | Train acc | Val acc |
|---|---|---|---|---|---|
| Smoke | 50,050 / 121,090 | train 2,000 · val 500 | 2 | 55.00% | 49.69% |
| Light | 198,402 / 532,482 | train 4,000 · val 800 | 3 | 77.50% | 59.69% |

- Smoke의 학습 parameter 50,050은 마지막 TransformerBlock 49,792 + Final LayerNorm 128 + 새 Output Head 130(64×2+2)과 일치함. 위의 학습 범위 표대로 동결과 해제가 적용된 것을 확인함.
- Smoke backbone은 val 정확도 49.69%로 무작위 추측 수준임. 사전 학습이 거의 되지 않아(1 epoch, 깨진 문장 생성) 쓸 만한 문맥 표현이 없었던 것으로 보임.
- Light backbone은 val 59.69%로 Smoke보다 약 10%p 높음. 같은 분류 방식이라도 backbone의 사전 학습 정도가 결과를 좌우함.
- Light는 train 정확도가 50% → 77.5%로 오르는 동안 val은 56.6% → 59.7%에 그쳤고, val loss도 ln 2(0.693) 근처에 머묾. 3 epoch째에는 과적합 신호가 보임.
- Padding 불변성 검증: 같은 문장에 padding 길이만 다르게(2개, 8개) 붙였을 때 `last_token_logits` 결과는 동일(True), 교재식 `[:, -1, :]` 결과는 달라짐(False).
