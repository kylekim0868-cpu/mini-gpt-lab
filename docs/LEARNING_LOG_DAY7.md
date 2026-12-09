## Day 7 - GPTModel, 텍스트 생성, 학습 루프

### 1. 오늘 직접 구현한 것

- `GPTModel.forward()`
  - Token Embedding과 Position Embedding을 더해 입력 표현을 구성함.
  - Embedding Dropout, TransformerBlocks, final_norm, out_head를 연결함.
  - Token ID `(B,T)`를 Vocabulary Logits `(B,T,V)`로 변환하는 전체 흐름을 구성함.

- `generate_text_simple()`
  - 모델의 context_length를 고려하여 입력 범위를 제한함.
  - 마지막 토큰 위치의 Logits에서 argmax를 통해 다음 토큰 ID를 선택함.
  - 선택한 토큰을 기존 입력에 추가하고 반복하는 자기회귀 생성 방식을 구현함.

- `calc_loss_batch()`
  - Logits와 Target의 Shape를 Cross Entropy에 맞게 변환함.
  - 각 위치의 다음 토큰 예측 결과와 실제 정답을 비교하여 Loss를 계산함.

### 2. 오늘 확인한 Shape와 수식

#### GPTModel의 전체 Forward 흐름

| 단계 | Shape |
|---|---|
| Input Token IDs | (B,T) |
| Token Embedding | (B,T,C) |
| Position Embedding | (T,C) |
| Embedding 덧셈 | (B,T,C) |
| Embedding Dropout | (B,T,C) |
| TransformerBlocks × N | (B,T,C) |
| Final LayerNorm | (B,T,C) |
| Output Head | (B,T,V) |

#### Output Head

TransformerBlock을 거친 은닉 표현은 각 토큰의 문맥 정보가 반영된 특징값임. Output Head에서는 해당 특징값을 Vocabulary에 존재하는 각 토큰의 점수로 변환함.

- 입력: `(B,T,C)`
- 가중치: `(C,V)` — 수학적 행렬곱 기준
- 출력: `(B,T,V)`

Day 6에서 공부한 FeedForward의 Linear 연산과 동일한 원리이며, 출력 차원이 Vocabulary 크기라는 점에서 차이가 있음.

#### Next-token Loss

예시 문장: `I like music .`

- Input: `[I, like, music]`
- Target: `[like, music, .]`

각 위치에서 다음 토큰을 예측하고 실제 Target과 비교함.

| Input | 예측 대상 |
|---|---|
| I | like |
| like | music |
| music | . |

Cross Entropy 계산을 위해 다음과 같이 Shape를 변환함.

- Logits: `(B,T,V)` → `(B*T,V)`
- Target: `(B,T)` → `(B*T,)`

모든 토큰 위치의 Loss를 계산하고 평균을 구함.

#### Greedy Decoding

학습할 때는 모든 토큰 위치의 Logits를 사용하지만, 텍스트를 생성할 때는 마지막 위치의 Logits만 사용함.

- 전체 Logits: `(B,T,V)`
- 마지막 위치 선택: `(B,V)`
- Argmax: `(B,1)` — `keepdim=True` 기준
- 기존 입력에 다음 토큰 추가: `(B,T+1)`

생성된 토큰을 다시 입력에 포함하여 다음 토큰을 예측하는 과정을 반복함.

#### 유지되어야 하는 조건

- TransformerBlock을 반복해서 거쳐도 `(B,T,C)` Shape는 유지되어야 함.
- Output Head에서는 T가 아닌 마지막 특징 차원 C를 V로 변환해야 함.
- Loss 계산 시 Logits와 Target의 각 토큰 위치가 대응되어야 함.
- 생성 과정에서 모델에 전달하는 입력 길이는 context_length를 초과하지 않아야 함.
- 텍스트 생성 과정에서는 모델의 가중치를 갱신하지 않음.

### 3. 막힌 지점과 해결 과정

#### 은닉 표현과 Logits의 차이

처음에는 TransformerBlock을 모두 거친 결과가 다음 토큰에 대한 점수라고 생각했음.

하지만 final_norm까지의 출력은 문맥 정보가 반영된 은닉 표현이며, 아직 Vocabulary에 대한 점수가 아님. 이후 Output Head의 Linear 연산을 통해 C개의 특징값을 V개의 Logits로 변환해야 다음 토큰을 예측할 수 있음.

#### Cross Entropy에서 B와 T를 합치는 이유

처음에는 단순히 Cross Entropy의 입력을 2차원으로 만들기 위한 Shape 변환이라고 이해했음.

B개의 시퀀스에 존재하는 T개의 토큰 위치를 각각 독립적인 다음 토큰 분류 문제로 취급하기 때문에 B*T로 펼치는 것임을 확인함. Shape를 변환하더라도 Logits와 Target의 대응 관계는 유지되어야 함.

#### 학습과 텍스트 생성의 차이

학습과 생성 모두 동일한 GPTModel의 Forward를 사용하지만, 출력된 Logits를 사용하는 방식이 다름.

- 학습: 모든 토큰 위치의 Logits를 Target과 비교하고 가중치를 갱신함.
- 생성: 마지막 토큰 위치의 Logits에서 다음 토큰을 선택하고 입력에 추가함.

생성한 토큰을 다시 입력에 사용하는 자기회귀 방식은 가중치를 갱신하는 학습 과정과는 별개임.

#### 학습 루프와 역전파

이전에 NumPy로 신경망을 구현할 때는 각 계층의 backward를 직접 구현했지만, PyTorch에서는 Autograd가 Forward 과정에서 기록한 연산 그래프를 기반으로 기울기를 계산함.

- `optimizer.zero_grad()`: 기울기 초기화
- `loss.backward()`: 기울기 계산
- `optimizer.step()`: 가중치 갱신

기울기를 계산하는 과정과 실제 가중치를 갱신하는 과정이 분리되어 있음을 확인함.

#### 초기 Loss와 Tiny-batch Overfit

초기 Loss가 ln(V) 근처에 형성되는 이유를 균등 확률과 Cross Entropy의 관계를 통해 확인함.

또한 작은 Batch를 반복 학습하는 것은 모델의 일반화 성능을 확인하기 위한 것이 아니라, Forward부터 Loss 계산, Backward, 가중치 갱신까지의 과정이 정상적으로 연결되어 있는지 확인하기 위한 것임을 이해함.

### 4. 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
|---|---|---|
| 과제 명세 및 코드 주석 | GPTModel의 전체 구조와 구현 범위 | 계층별 입력 및 출력 Shape 정리 |
| AI | Output Head의 Linear 연산 | 작은 행렬을 이용한 Logits 계산 |
| AI | Cross Entropy와 Flatten의 관계 | Input과 Target의 위치별 대응 확인 |
| AI | 초기 Loss가 ln(V)인 이유 | 균등 확률을 가정하여 수식 전개 |
| AI | 학습과 자기회귀 생성의 차이 | 전체 Logits와 마지막 위치 Logits 비교 |
| AI | Tiny-batch Overfit의 목적과 한계 | 확인 가능한 항목과 불가능한 항목 구분 |

### 5. 오늘 학습한 내용 정리

Day 2부터 개별적으로 공부했던 BPE, Embedding, Attention, LayerNorm, FeedForward, TransformerBlock을 하나의 GPTModel로 연결함.

각 계층의 연산을 이해하는 것에서 나아가 Token ID가 최종적으로 Vocabulary Logits로 변환되고, 해당 Logits가 학습과 텍스트 생성에서 각각 어떻게 사용되는지 정리함.

특히 Output Head가 TransformerBlock에서 추출한 특징을 실제 예측 대상에 대한 점수로 변환하는 계층이라는 점을 확인함. 이는 이후 감성 분류 모델에서 기존 Backbone을 유지하고 Output Head를 교체하는 방식과도 연결됨.

### 6. 구현 검증

- `pytest tests/test_model.py tests/test_train.py -v`
- `python tools/selfcheck.py --day 7 --trace`
- 초기 Loss와 ln(vocab_size) 비교
- Tiny-batch 반복 학습에 따른 Loss 감소 확인
- Greedy Decoding의 출력 길이 및 context_length 제한 확인

실제 실행 결과는 테스트 이후 기록할 예정임.

### 7. 코드 없이 답할 질문들

**1. `train_model_simple`에서 optimizer의 실행 순서와 `evaluate_model`에서 평가 모드를 사용하는 이유는 무엇인가?**

- `optimizer.zero_grad()`: 이전 학습에서 누적된 기울기를 초기화함.
- `loss.backward()`: Loss를 기준으로 각 파라미터의 기울기를 계산함.
- `optimizer.step()`: 계산된 기울기를 이용해 가중치를 갱신함.

- `model.eval()`은 Dropout을 비활성화함. 학습할 때는 과적합을 완화하기 위해 일부 특징값을 무작위로 0으로 만들지만, 평가할 때는 이러한 무작위성 없이 모델의 성능을 측정해야 하기 때문임.
- `torch.no_grad()`는 평가 시 역전파가 필요하지 않으므로 연산 그래프 기록을 비활성화하여 불필요한 메모리 사용과 연산 비용을 줄임.
- 평가가 끝난 후에는 다시 학습을 진행해야 하므로 `model.train()`으로 복귀함.

**2. Token ID는 어떻게 Vocabulary Logits가 되며 Next-token Loss는 어떻게 계산하는가?**

- Token ID는 Token Embedding과 Position Embedding을 통해 `(B, T, C)` 형태로 변환됨.
- 이후 TransformerBlock과 final_norm을 거치고, out_head에서 Linear 연산을 통해 `(B, T, V)` 형태의 Logits로 변환됨.
- 각 위치에서 예측한 다음 토큰의 Logits와 Dataset에서 구성한 Target을 비교하여 Cross Entropy Loss를 계산함.

Loss 계산에서 B와 T를 합치는 이유는 `F.cross_entropy`에 각 토큰의 예측 결과와 정답을 대응시켜 전달하기 위함임.

- Logits: `(B, T, V)` → `(B*T, V)`
- Target: `(B, T)` → `(B*T,)`

B개의 시퀀스에 존재하는 T개의 예측을 총 B*T개의 분류 문제로 펼쳐 각각의 Loss를 계산하고 평균을 구함.

**3. final_norm 출력과 out_head의 Logits는 각각 무엇을 표현하는가?**

- final_norm 출력 `(B, T, C)`: 모든 TransformerBlock을 거치며 자기 자신과 이전 토큰의 문맥 정보가 반영되고, 정규화된 각 토큰의 최종 은닉 표현임.
- out_head의 Logits `(B, T, V)`: 최종 은닉 표현을 Vocabulary 차원으로 변환한 결과로, 다음에 올 각 후보 토큰에 대한 점수를 나타냄. Softmax 이전의 값이므로 아직 확률은 아님.

**4. Position Index가 Input과 같은 Device에 있어야 하는 이유는 무엇인가?**

- Input이 GPU에 존재하는데 Position Index가 CPU에 생성되면 Device 불일치로 인해 연산 과정에서 오류가 발생할 수 있음.
- 따라서 `torch.arange(T, device=in_idx.device)`를 사용하여 Input과 동일한 Device에 위치 인덱스를 생성함.

**5. 학습 전 Loss가 ln(vocab_size) 근처인 이유는 무엇인가?**

- 학습 전 모델이 모든 토큰을 비슷한 확률로 예측한다고 가정하면, Vocabulary 크기가 V일 때 각 토큰의 확률은 약 1/V임.
- Cross Entropy Loss는 정답 토큰의 확률에 음의 로그를 취하므로 다음과 같이 계산됨.

$$
L=-\ln\left(\frac{1}{V}\right)=\ln(V)
$$

- Vocabulary가 커질수록 균등 예측에서 정답 토큰의 확률은 낮아지고 Loss는 커짐.
- 실제 초기 가중치는 무작위로 설정되므로 정확히 ln(V)가 되는 것은 아니며, 초기 Loss가 정상적인 범위인지 판단하는 기준으로 사용함.

**6. Tiny-batch Overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?**

확인하는 것

- Input과 Target 구성부터 Loss 계산까지의 흐름이 정상적으로 연결되어 있는가?
- 역전파를 통해 각 파라미터에 기울기가 전달되는가?
- Optimizer가 가중치를 갱신하고, 반복 학습에 따라 Loss가 감소하는가?

확인하지 못하는 것

- 학습하지 않은 데이터에 대한 일반화 성능
- 새로운 문장에 대한 예측 및 생성 품질
- 전체 모델 구현의 정확성
  - 예: Causal Mask가 잘못되어 미래 토큰을 참조하더라도 작은 Batch에서는 Loss가 똑같이 감소함. 따라서 Overfit이 된다고 해서 구현이 올바르다고 보장할 수는 없음.

작은 Batch를 반복 학습하는 목적은 좋은 모델을 만드는 것이 아니라, 학습 과정이 정상적으로 동작하는지 확인하기 위한 디버깅 절차임.

**7. Output Head에서 왜 C가 V로 변하는가?**

- C는 각 토큰의 문맥 정보가 반영된 특징값의 개수이고, V는 Vocabulary에 존재하는 전체 토큰의 개수임.
- 다음 토큰을 예측하려면 Vocabulary에 존재하는 모든 토큰에 대한 점수가 필요함.
- 따라서 Linear 계층에서 `(C, V)` 크기의 가중치 행렬을 곱하여 각 토큰의 특징값을 V개의 Logits로 변환함.

$$
(B,T,C)\times(C,V)\rightarrow(B,T,V)
$$

Day 6의 FeedForward에서 Linear를 통해 특징 차원을 확장했던 것과 동일한 행렬 연산 원리임.

참고로 `nn.Linear`는 실제로 가중치를 `(V, C)` 형태로 저장하고 `x @ W.T`로 계산함. 수식상으로는 `(C, V)` 행렬을 곱하는 것과 같음.

