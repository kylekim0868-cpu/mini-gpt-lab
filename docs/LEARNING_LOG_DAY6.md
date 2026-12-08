## Day 6 - LayerNorm, FeedForward, TransformerBlock

### 오늘 직접 구현한 것

- `LayerNorm.forward`: 토큰별 평균과 분산을 계산하고 정규화한 뒤 scale과 shift 적용
- `FeedForward`: Linear → GELU → Linear 구조 구성
- `TransformerBlock.forward`: LayerNorm, Attention, FeedForward, Residual Connection 연결

### 오늘 확인한 shape와 수식

**1. LayerNorm**

입력 Tensor `(B, T, C)`에서 마지막 차원인 C를 기준으로 평균과 분산을 계산함.

| 구분 | Shape |
| --- | --- |
| 입력 | `(B, T, C)` |
| 평균, 분산 | `(B, T, 1)` |
| 정규화 결과 | `(B, T, C)` |
| scale, shift | `(C,)` |
| 최종 출력 | `(B, T, C)` |

$$
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

$$
y=\gamma\hat{x}+\beta
$$

scale과 shift는 모델 초기화 시 각각 1과 0으로 설정되며, 이후 역전파를 통해 학습되는 파라미터임.

**2. FeedForward**

Attention은 토큰 간 정보를 가져오는 연산이고, FeedForward는 문맥 정보가 반영된 각 토큰의 특징값을 독립적으로 변환하는 연산임.

| 연산 | Shape |
| --- | --- |
| 입력 | `(B, T, C)` |
| Linear 1 | `(B, T, 4C)` |
| GELU | `(B, T, 4C)` |
| Linear 2 | `(B, T, C)` |

$$
Y=XW+b
$$

Linear에서 특징 차원을 확장하는 것은 기존 특징값을 복제하는 것이 아니라, 출력 차원이 더 큰 가중치 행렬을 곱하여 새로운 특징값의 조합을 만드는 것임.

GELU를 통해 비선형성을 추가하며, 마지막 Linear에서는 다시 기존 차원으로 변환함.

**3. Residual Connection**

$$
y=x+F(x)
$$

$$
\frac{dy}{dx}=1+F'(x)
$$

기존 입력을 변환된 결과에 더하는 구조임. 역전파에서는 F를 거치는 경로와 기존 입력으로 직접 전달되는 경로가 존재함.

**손으로 확인한 예시**

$$
F(x)=0.1x
$$

Shortcut이 없는 경우 5개의 계층을 거치면서 기울기가 다음과 같이 감소함.

$$
1\times0.1^5=0.00001
$$

Shortcut이 있는 경우에는 각 계층에서 기존 입력으로 직접 전달되는 기울기가 추가됨.

$$
1\times(1+0.1)^5=1.61051
$$

실제 신경망의 연산을 단순화한 예시이며, Residual Connection이 기울기 소실을 완화하는 원리를 확인하기 위해 사용함.

여기서 중요한 것은 기울기가 커진다는 점이 아니라, $(1+F'(x))^5$를 전개하면 F를 하나도 거치지 않는 **1이라는 항이 항상 남는다**는 점임. 각 계층의 $F'(x)$가 아무리 작아도 이 직접 경로 덕분에 기울기가 0으로 사라지지 않음.

**4. TransformerBlock 전체 흐름**

```text
Input (B, T, C)
    ↓
LayerNorm 1
    ↓
Multi-Head Attention
    ↓
Dropout
    ↓
Residual Connection
    ↓
LayerNorm 2
    ↓
Linear (C → 4C)
    ↓
GELU
    ↓
Linear (4C → C)
    ↓
Dropout
    ↓
Residual Connection
    ↓
Output (B, T, C)
```

**유지되어야 하는 조건**

- LayerNorm은 토큰별로 특징 차원에 대해 정규화해야 함.
- FeedForward는 다른 토큰의 정보를 직접 참조하지 않아야 함.
- Residual Connection에서 더하는 두 Tensor의 Shape가 동일해야 함.
- TransformerBlock의 입력과 출력 Shape가 동일해야 함.

### 막힌 지점과 해결 과정

**1. 역전파를 구현하지 않았는데 scale과 shift를 먼저 사용하는 이유**

이전 NumPy 실습에서는 역전파를 직접 구현했기 때문에 학습 가능한 파라미터를 선언하는 시점과 학습하는 시점이 헷갈렸음.

PyTorch에서는 `nn.Parameter`를 통해 학습할 파라미터를 미리 선언하고, Forward 과정에서 해당 값을 사용함. 이후 Autograd가 기울기를 계산하고 Optimizer가 파라미터를 갱신하는 구조임을 확인함.

**2. Residual Connection에서 기울기가 더해지는 이유**

곱셈 노드에서는 전달받은 기울기에 상대편 입력값을 곱하는데, Residual Connection에서는 왜 미분값을 더하는지 이해하기 어려웠음.

계산 그래프를 통해 확인한 결과, 곱셈 노드의 미분 방식이 달라지는 것이 아니라 동일한 입력에서 두 개의 경로가 생성되기 때문에 각 경로에서 계산된 기울기를 합산하는 것임.

```text
y = x + 0.1x

Shortcut 경로: 1
곱셈 노드 경로: 1 × 0.1

최종 기울기: 1 + 0.1 = 1.1
```

**3. Linear에서 사용하는 가중치의 생성 시점**

Token Embedding을 시작으로 각 계층의 연산이 순차적으로 이루어지는데, 이때 사용하는 가중치가 언제 생성되는지 궁금했음.

모델을 생성하는 시점에 각 계층의 가중치가 독립적으로 초기화되며, Forward에서는 앞 계층의 출력값과 미리 생성된 가중치를 이용해 연산함.

Token Embedding에서 다음 계층으로 전달하는 것은 가중치 자체가 아니라 가중치를 이용해 계산한 결과임.

**4. Transformer 내부에서 Linear가 사용되는 위치**

Linear가 FeedForward에서 처음 등장하는 계층이라고 생각했으나, 이전에 구현한 Attention에서도 Q, K, V 생성과 Output Projection에 동일한 연산이 사용되고 있었음.

| 위치 | 차원 변화 |
| --- | --- |
| Query Projection | C → C |
| Key Projection | C → C |
| Value Projection | C → C |
| Output Projection | C → C |
| FeedForward Linear 1 | C → 4C |
| FeedForward Linear 2 | 4C → C |

각각 독립적인 가중치를 사용하지만, 기본적으로 행렬 곱셈과 Bias 덧셈을 수행하는 동일한 연산 구조임.

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| Day 6 과제 명세 | TransformerBlock 구성 | Forward 연산 순서 확인 |
| 기존 MNIST 학습 내용 | Affine, 활성화 함수, 역전파 | FeedForward 및 Residual Connection과 비교 |
| 기존 Day 4~5 학습 내용 | Attention의 Linear 연산 | QKV와 FeedForward의 행렬 연산 비교 |
| ChatGPT | LayerNorm, 기울기 소실, 가중치 초기화 | 작은 행렬과 계산 그래프를 통해 확인 |


### 코드 없이 답할 질문들

**1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?**

- 입력 `(B, T, C)`에서 각 토큰의 C개 특징값을 묶어 평균과 분산을 계산한다. 다른 토큰이나 배치의 값을 섞지 않고 각 토큰을 독립적으로 정규화함.
- 각 토큰의 특징값은 Attention과 FeedForward를 거치면서 계속 갱신되는데, 여러 계층을 반복해서 거치다 보면 특징값의 크기와 분포가 달라질 수 있음. 이를 평균 0, 분산 1에 가깝게 만들어 이후 계층에서의 연산과 학습을 안정화함.
- 배치 차원(B)을 기준으로 정규화하면 함께 입력된 다른 문장에 따라 동일한 토큰의 정규화 결과가 달라질 수 있음. LayerNorm은 배치 크기나 구성에 의존하지 않기 때문에 학습과 추론에서 동일한 방식으로 정규화할 수 있음.
- 토큰 차원(T)을 기준으로 정규화하면 미래 토큰의 값이 이전 토큰의 평균과 분산 계산에 반영될 수 있음. 이는 GPT에서 Causal Mask를 통해 미래 토큰의 참조를 제한하는 목적에 어긋남.
- 따라서 각 토큰이 가진 C개의 특징값만을 기준으로 정규화하여 다른 토큰이나 배치에 영향을 받지 않으면서 연산을 안정화함.

| 정규화 기준 | 발생하는 문제 또는 특징 |
| --- | --- |
| B (Batch) | 다른 문장의 영향을 받음 |
| T (Token) | 미래 토큰의 정보가 유입될 수 있음 |
| C (Feature) | 각 토큰 내부에서 독립적으로 정규화 가능 |

**1-1. LayerNorm이 평균을 0, 분산을 1로 만든 뒤 다시 Scale과 Shift를 적용하는 이유는 무엇인가?**

- 모든 토큰의 특징값을 정규화된 상태로만 사용하면 모델의 표현 범위가 제한될 수 있음. 따라서 정규화 이후 Scale과 Shift를 적용하여 모델이 학습에 적합한 특징값의 크기와 위치를 조절할 수 있도록 함.
- Scale(γ)은 각 특징값의 크기를 확대하거나 축소하고, Shift(β)는 각 특징값을 이동시킴. 이를 통해 특정 특징을 강조하거나 약화하고, 이후 활성화 함수에 전달되는 값의 범위도 조절할 수 있음.
- Scale과 Shift는 각각 `(C,)`의 Shape를 가지며, 모든 토큰에서 공유됨.
- Scale과 Shift는 각각 1과 0으로 초기화되며, 평균과 분산처럼 입력에 따라 계산되는 값이 아니라 역전파를 통해 갱신되는 학습 가능한 파라미터임.

$$
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

$$
y=\gamma\hat{x}+\beta
$$

**즉, 정규화는 입력값의 분포를 안정화하기 위한 연산이고, Scale과 Shift는 정규화된 값을 모델이 필요한 형태로 조절하기 위한 연산임.**


**2. Attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?**

- Attention이다. GPT의 Attention은 Causal Mask를 통해 자기 자신과 이전 토큰만 참조하며, Q와 K의 내적을 통해 토큰 간 연관성 점수를 계산한다. 이를 기반으로 V의 가중합을 구하여 각 토큰에 문맥 정보를 반영함.
- FeedForward는 Attention을 통해 문맥 정보가 반영된 각 토큰의 특징값을 독립적으로 변환함. 모든 토큰에 동일한 가중치를 사용하지만, 토큰 사이의 정보를 직접 섞지는 않음.
- Attention은 토큰 차원(T)에서 정보를 섞는 연산이고, FeedForward는 특징 차원(C)에서 정보를 변환하는 연산임.
- FeedForward는 Linear를 통해 특징 차원을 C에서 4C로 확장하고, GELU를 통해 비선형성을 추가한 뒤 다시 C로 축소함. 이를 통해 단순한 선형 변환으로 표현하기 어려운 특징을 학습할 수 있음.


**3. Shortcut(Residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?**

- Residual Connection은 기존 입력값과 변환된 결과를 원소별로 더하는 연산이기 때문에 두 Tensor의 Shape가 동일해야 함.
- 기존 입력의 각 특징값에 변환 과정에서 얻은 특징값을 더하여 기존 정보를 유지하면서 새로운 정보를 반영하는 구조임.
- FeedForward에서 특징 차원을 C에서 4C로 확장한 뒤 다시 C로 축소하는 이유도 기존 입력과 Residual Connection을 수행하기 위함임.
- 또한 입력과 출력의 표현 크기를 동일하게 유지함으로써 여러 TransformerBlock을 연속적으로 쌓을 수 있음.

$$
Y=X+F(X)
$$

| 구분 | Shape |
| --- | --- |
| 기존 입력 X | `(B, T, C)` |
| FeedForward 차원 확장 | `(B, T, 4C)` |
| FeedForward 차원 축소 F(X) | `(B, T, C)` |
| Residual Connection 결과 | `(B, T, C)` |


### 추가로 정리한 질문

**4. Attention 이후에 FeedForward가 필요한 이유는 무엇인가?**

- Attention은 이전 토큰과 현재 토큰의 정보를 가져와 문맥을 반영하는 연산임.
- FeedForward는 해당 문맥 정보가 반영된 각 토큰의 특징값을 비선형적으로 변환하여 더 복잡한 특징을 표현하기 위함임.

**5. Residual Connection은 기울기 소실을 어떻게 완화하는가?**

- 기존 입력을 출력에 직접 더함으로써 역전파 시 변환 계층을 거치지 않고 기울기가 전달되는 경로를 생성함.
- 동일한 입력에 대해 각 경로에서 전달된 기울기를 합산하는 구조임.

**6. FeedForward에서 두 Linear 사이에 GELU를 사용하는 이유는 무엇인가?**

- Linear만 연속해서 사용하면 여러 번의 행렬 연산을 하나의 Affine 변환으로 표현할 수 있음.
- GELU를 통해 비선형성을 추가하여 단순한 선형 변환으로 표현하기 어려운 특징을 학습할 수 있도록 함.



