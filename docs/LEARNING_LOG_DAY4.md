## Day 4 - 2026-12-03

### 오늘 직접 구현한 것

- Scaled Dot-Product Attention의 계산 과정 학습
- Q, K, V 생성부터 Attention Score, Scaling, Causal Mask, Softmax, Value의 가중합까지 각 연산의 역할 정리

코드 작성 과정 자체보다는 각 연산이 왜 필요한지, 행렬 곱셈을 통해 어떻게 토큰 간 문맥 정보가 반영되는지를 이해하는 데 집중함.

### 오늘 확인한 shape와 수식

Batch Size를 B, 토큰 개수를 T, 입력 임베딩 차원을 C, Head의 차원을 D라고 설정함.

| 연산 | Shape |
| --- | --- |
| 입력 X | `(B, T, C)` |
| Q, K, V | `(B, T, D)` |
| K 전치 | `(B, D, T)` |
| Attention Score | `(B, T, T)` |
| Scaling | `(B, T, T)` |
| Causal Mask 적용 | `(B, T, T)` |
| Softmax | `(B, T, T)` |
| Attention Weight × V | `(B, T, D)` |

**Q, K, V 생성**

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

**Attention Score 계산**

$$
S=QK^T
$$

**Scaling, Causal Mask, Softmax**

$$
A=\operatorname{Softmax}\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)
$$

**최종 Attention 결과**

$$
Z=AV
$$

**손으로 확인한 예시**

토큰이 3개이고 각 토큰의 Query와 Key 차원이 2라고 가정함.

```text
Q = [[3, 2],
     [3, 1],
     [2, 1]]

K = [[1, 3],
     [2, 3],
     [1, 2]]
```

K를 전치하여 Q와 곱하면 다음과 같은 Attention Score가 생성됨.

```text
QK^T = [[9, 12, 7],
        [6,  9, 5],
        [5,  7, 4]]
```

각 행은 정보를 가져오려는 토큰이고, 각 열은 참고할 대상 토큰임.

이후 Scaling, Causal Mask, Softmax를 적용하고 V와 곱하여 문맥 정보가 반영된 벡터를 생성하는 과정까지 손계산 예시로 정리함.

**유지되어야 하는 조건**

- Query와 Key의 마지막 차원이 동일해야 함.
- Attention Score의 마지막 두 차원은 `(T, T)`여야 함.
- Causal Mask를 적용하면 미래 토큰의 Attention Weight는 0이 되어야 함.
- 대각선은 현재 토큰 자신을 의미하므로 가리지 않아야 함.
- Dropout 적용 전 Softmax 결과는 각 행의 합이 1이어야 함.
- Attention 결과의 토큰 개수는 입력과 동일해야 함.

### 막힌 지점과 해결 과정

**막힌 지점**

- Q, K, V가 어떤 값을 가지고 있으며, 이 값들이 어떻게 만들어지는지 이해하기 어려웠음.
- Attention Weight와 학습 가능한 가중치의 차이가 명확하지 않았음.
- Attention 전체 수식은 알고 있었지만, 각 행렬의 계산 결과가 다음 연산으로 어떻게 전달되는지 연결하기 어려웠음.
- Scaling에서 왜 head_dim 자체가 아닌 제곱근으로 나누는지 궁금했음.

**확인 과정**

- Q, K, V 자체가 학습되는 것이 아니라 이를 생성하는 가중치 행렬이 학습된다는 점을 확인함.
- 이전 MNIST 실습에서 구현한 Affine 계층과 Q, K, V의 생성 과정이 동일한 행렬 곱셈 원리를 사용한다는 점을 확인함.
- 작은 입력 행렬과 가중치 행렬을 설정하여 Q, K, V 생성부터 Attention 결과까지 단계별로 계산하는 예시를 정리함.
- Attention Score와 Attention Weight를 구분하고, Softmax를 통해 관련성 점수가 참고 비율로 변환되는 과정을 확인함.
- 내적 차원에 따른 분산 증가와 Scaling의 관계를 정리함.

**정리**

Attention을 하나의 수식으로 볼 때는 각 연산의 역할을 연결하기 어려웠음. Q와 K를 통해 정보를 얼마나 가져올지 결정하는 과정과 V를 통해 실제 정보를 가져오는 과정으로 나누어 이해함.

또한 Attention Weight는 직접 학습하는 파라미터가 아니라, 학습된 가중치와 현재 입력을 통해 Forward 과정에서 계산되는 값이라는 점을 구분함.

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| Transformer Explainer | Q, K, V 및 Attention 계산 흐름 | 시각화 자료를 통해 연산 순서 확인 |
| ChatGPT | QKV 생성, Scaling, Causal Mask, Softmax | 작은 행렬을 이용한 단계별 계산 |
| 이전 MNIST 실습 | Affine 계층과 가중치 학습 | QKV 생성 방식과 비교 |
| attention.py 제공 주석 | Multi-Head Attention의 입력 및 출력 Shape | Single-Head Attention과의 연결 관계 확인 |


### 코드 없이 답할 질문들

**0. 한 token이 다른 token을 얼마나 참고할지를 어떤 계산으로 정하는가?**

각 토큰의 임베딩 벡터에 가중치 행렬을 곱하여 Q, K, V를 생성한 후 Attention을 계산한다.

- Q(Query): 현재 토큰이 어떤 정보를 찾고 있는가?
- K(Key): 각 토큰이 어떤 정보를 가지고 있는가?
- V(Value): 다른 토큰에 전달할 정보는 무엇인가?

Attention 계산은 크게 두 단계로 구분할 수 있다.

**1단계: 다른 토큰을 얼마나 참고할지 결정**

Q와 K의 전치행렬을 곱하여 각 토큰의 Query와 다른 토큰의 Key 사이의 관련성을 계산한다. 이를 Attention Score라고 한다.

이후 Scaling을 통해 Score의 크기를 조절하고, Causal Mask를 적용하여 미래 토큰을 참고하지 못하도록 제한한다. 마지막으로 Softmax를 적용하여 각 토큰을 얼마나 참고할지 나타내는 Attention Weight를 구한다.

**2단계: 다른 토큰의 정보를 가져와 결합**

계산된 Attention Weight를 V에 곱하여 가중합을 구한다. 참고 비율이 높은 토큰의 정보는 더 많이 반영되고, 참고 비율이 낮은 토큰의 정보는 적게 반영된다.

이 과정을 통해 각 토큰의 벡터에 주변 문맥 정보가 반영된다. GPT에서는 Causal Mask로 인해 현재 위치까지의 토큰만 참고할 수 있으므로, 마지막 토큰은 입력 시퀀스 전체의 문맥 정보를 참고할 수 있다.


**1. attention score의 (i, j)는 무엇을 뜻하는가?**
i: i번째 토큰의 쿼리 (정보를 가져오려는 토큰)
j: j번째 토큰의 키 (정보를 참고할 대상 토큰)
Score(i, j): i번째 토큰의 쿼리와 j번째 토큰의 키를 내적한 관련성 점수
![Attention Score (i, j)](day4_attn_score.png)


**2. score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?**

- Q와 K의 내적 과정에서 벡터의 차원(head_dim)이 커질수록 곱해서 더하는 항의 개수가 증가하여 Score의 분산이 커질 수 있음.
- Score 간의 차이가 커지면 Softmax 결과가 특정 토큰에 과도하게 집중되고, 역전파 과정에서 기울기가 작아질 수 있음.
- 이를 완화하기 위해 head_dim의 제곱근으로 Score를 나누어 값의 크기를 조절하고 학습을 안정화함.

$$
S = \frac{QK^T}{\sqrt{d_k}}
$$

**왜 제곱근으로 나누는가?**

Q와 K의 각 원소가 서로 독립적이고 평균 0, 분산 1이라고 가정하면, 내적 결과의 분산은 head_dim에 비례하여 증가함.

$$
Q \cdot K = \sum_{i=1}^{d_k} q_i k_i
$$

- 내적 결과의 분산: $d_k$
- 내적 결과의 표준편차: $\sqrt{d_k}$

| head_dim | 내적의 분산 | 내적의 표준편차 |
| --- | --- | --- |
| 4 | 4 | 2 |
| 16 | 16 | 4 |
| 64 | 64 | 8 |
| 256 | 256 | 16 |

따라서 표준편차에 해당하는 제곱근으로 나누면 분산을 1로 조절할 수 있음.

$$
\operatorname{Var}\left(
\frac{Q \cdot K}{\sqrt{d_k}}
\right)
= \frac{d_k}{d_k} = 1
$$

**Scaling 적용 전후 비교**

head_dim이 64이고 Score가 [2, 8, 16]이라고 가정함.

- Scaling 적용 전: [2, 8, 16]
- Scaling 적용 후: [0.25, 1, 2]

| 토큰 | 적용 전 Softmax | 적용 후 Softmax |
| --- | --- | --- |
| 토큰 1 | 0.00008% | 11.27% |
| 토큰 2 | 0.03354% | 23.85% |
| 토큰 3 | 99.96638% | 64.88% |

Scaling을 적용하면 Score 간의 차이가 줄어들어
Softmax 결과가 특정 토큰에 과도하게 집중되는 것을 완화할 수 있음.

**정리**

- 내적 차원 증가 → Score의 분산 증가
- Score 간의 차이 증가 → Softmax 과도한 집중
- Softmax 과도한 집중 → 기울기 감소
- sqrt(head_dim)으로 나눔 → Score 크기 조절 및 학습 안정화

단, 실제 학습에서는 Q와 K가 독립성 및 평균 0, 분산 1이라는
가정을 항상 만족하지 않으므로 Scaling 이후의 분산이
반드시 1이 되는 것은 아님.


**3. causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?**

- Attention Score의 대각선(i = j)은 현재 토큰의 Query와
  자기 자신의 Key 사이의 관련성 점수를 의미함.
- 다음 토큰을 예측하기 위해서는 이전 토큰뿐만 아니라
  현재 토큰 자신의 정보도 참고할 수 있어야 함.
- 대각선까지 가리면 첫 번째 토큰은 참고할 수 있는
  토큰이 없어 Softmax 계산에서 NaN이 발생할 수 있음.
- 따라서 현재 토큰과 이전 토큰은 보존하고,
  미래 토큰에 해당하는 영역만 Masking함.

| 조건 | 의미 | Masking 여부 |
| --- | --- | --- |
| i > j | 이전 토큰 | X |
| i = j | 현재 토큰 | X |
| i < j | 미래 토큰 | O |

$$
M_{ij} =
\begin{cases}
0 & j \leq i \\
-\infty & j > i
\end{cases}
$$

![Causal Mask](day4_causal_mask.png)