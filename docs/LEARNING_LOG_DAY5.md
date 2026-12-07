## Day 5 - Multi-Head Attention

### 오늘 직접 구현한 것

- `MultiHeadAttention.forward`의 구현 과정
- Q, K, V를 생성하고 각 토큰의 특징값을 Head 단위로 분리
- Day 4에서 구현한 `scaled_dot_product_attention` 함수 재사용
- 각 Head의 Attention 결과를 결합하고 Output Projection 적용

Day 4에서 Attention 계산 원리를 공부했기 때문에 이번에는 새로운 연산보다는 Tensor의 차원을 변경하고, 여러 Head의 Attention을 동시에 계산하는 구조를 이해하는 데 집중함.

### 오늘 확인한 shape와 수식

- B: Batch Size
- T: Sequence Length
- C: Embedding Dimension
- H: Head 개수
- D: Head Dimension

입력 차원과 출력 차원이 동일하다고 가정함.

$$
D = \frac{C}{H}
$$

| 연산 | Shape |
| --- | --- |
| 입력 X | `(B, T, C)` |
| Q, K, V 생성 | `(B, T, C)` |
| reshape | `(B, T, H, D)` |
| transpose | `(B, H, T, D)` |
| Attention Score | `(B, H, T, T)` |
| Scaling, Mask, Softmax | `(B, H, T, T)` |
| V 가중합 | `(B, H, T, D)` |
| transpose | `(B, T, H, D)` |
| Head 결합 | `(B, T, C)` |
| Output Projection | `(B, T, C)` |

**손으로 확인한 예시**

토큰 개수가 3개, 임베딩 차원이 4, Head 개수가 2라고 가정함.

```text
Q = [[1, 2, 3, 4],
     [2, 3, 1, 2],
     [3, 1, 2, 1]]

Head 1          Head 2
[[1, 2],        [[3, 4],
 [2, 3],         [1, 2],
 [3, 1]]         [2, 1]]
```

토큰을 나누는 것이 아니라 각 토큰의 특징값을 Head 개수만큼 나누는 것임.

각 Head는 모든 토큰을 가지고 있으며, 서로 다른 특징값을 기반으로 Attention을 계산함.

Attention 계산 이후에는 동일한 토큰에 해당하는 각 Head의 결과를 특징 차원 기준으로 이어 붙임.

**유지되어야 하는 조건**

- 출력 차원은 Head 개수로 나누어떨어져야 함.
- Head를 분리하고 결합하는 과정에서 토큰의 순서가 바뀌면 안 됨.
- 각 Head의 Attention은 독립적으로 계산되어야 함.
- 미래 토큰을 변경해도 이전 토큰의 출력은 변하지 않아야 함.
- Head를 결합한 이후에는 분리하기 전의 출력 차원으로 돌아와야 함.

### 막힌 지점과 해결 과정

**막힌 지점**

- Single-Head에서 Multi-Head로 넘어갈 때 구체적으로 어떤 값이 나누어지는지 이해하기 어려웠음.
- `(B, T, C)`에서 `(B, H, T, D)`로 변환되는 과정이 잘 그려지지 않았음.
- Head마다 Attention 함수를 호출하지 않고 한 번에 계산할 수 있는 이유가 궁금했음.
- transpose 이후 contiguous()가 필요한 이유를 정리할 필요가 있었음.

**확인 과정**

- 작은 행렬을 설정하고 각 토큰의 특징값을 Head별로 나누는 과정을 시각화함.
- reshape는 특징값을 Head 단위로 구분하고, transpose는 Head 축과 Token 축의 순서를 변경하는 연산임을 확인함.
- 행렬 곱셈은 마지막 두 차원을 기준으로 이루어지므로 B와 H를 유지한 채 Attention을 계산할 수 있음을 확인함.
- transpose는 실제 메모리의 값이 아닌 데이터를 참조하는 방식을 변경하며, contiguous()는 변경된 축의 순서에 맞게 메모리를 재배치한다는 점을 정리함.

**정리**

처음에는 Multi-Head Attention에서 새로운 Attention 계산 방식이 사용되는 줄 알았으나, 기존 Single-Head Attention의 계산 방식을 그대로 사용하고 Tensor에 Head 차원을 추가하는 구조였음.

Head를 분리하고 결합하는 과정에서는 단순히 shape만 맞추는 것이 아니라 각 토큰과 Head에 해당하는 값의 배치도 유지해야 함.

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| attention.py 제공 주석 | Head 분리 및 결합, 전체 연산 순서 | 단계별 Shape 비교 |
| Day 4 학습 내용 | Scaled Dot-Product Attention | Single-Head와 Multi-Head의 계산 방식 비교 |
| ChatGPT | Head 분리, reshape, transpose, contiguous | 작은 행렬과 시각화 자료를 통해 확인 |
| Transformer Explainer | Multi-Head Attention 구조 | Head별 Attention 계산 및 결합 과정 확인 |

### 코드 없이 답할 질문들

**1. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?**

- 행렬 곱셈은 Tensor의 마지막 두 차원을 기준으로 수행되며, 앞의 차원은 독립적인 연산 단위로 취급됨.
- 따라서 (B, H, T, D)에서 B와 H를 유지한 채 각 Head의 Attention을 독립적으로 계산할 수 있음.
- 별도의 반복문 없이 Day 4에서 구현한 Attention 함수를 그대로 사용할 수 있음.


**2. multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?**

- 각 토큰의 특징값을 여러 Head로 나누어 서로 다른 Q, K, V를 기반으로 Attention을 계산함.
- Single-Head에서는 토큰 간 참고 비율이 한 종류만 존재하지만, Multi-Head에서는 Head마다 서로 다른 참고 비율을 계산할 수 있음.
- 이를 통해 토큰 간의 다양한 문맥적 관계를 학습할 수 있으며, 각 Head의 결과를 이어 붙인 후 Output Projection을 통해 다시 조합함.


**3. 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?**

- Causal Mask가 정상적으로 작동하여 미래 토큰의 정보가 이전 토큰의 Attention 결과에 영향을 주지 않는지 검증하는 것임.
- 특정 위치의 토큰은 자기 자신과 이전 토큰의 정보만 참고할 수 있으므로, 미래 토큰을 변경하더라도 이전 위치의 출력은 동일해야 함.
- 이를 통해 학습 과정에서 예측해야 할 토큰의 정보가 미리 누출되지 않는지 확인할 수 있음.


**4. transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?**

- transpose는 실제 메모리에 저장된 값의 순서를 변경하는 것이 아니라, Tensor의 축과 stride를 변경하여 데이터를 참조하는 방식을 바꿈.
- view는 기존 메모리 배치를 유지한 채 Tensor의 shape를 변경하므로, 변경하려는 shape와 메모리 배치가 호환되지 않으면 오류가 발생함.
- 따라서 contiguous()를 통해 변경된 축의 순서에 맞게 데이터를 연속적으로 재배치한 후 view를 사용함.
- reshape를 사용하면 필요한 경우 내부적으로 메모리를 복사하므로 contiguous()를 별도로 호출하지 않아도 됨.