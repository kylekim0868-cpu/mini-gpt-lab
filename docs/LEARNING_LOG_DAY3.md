## Day 3 - 2026-12-03

### 오늘 직접 구현한 것

- `GPTDatasetV1.__init__`의 슬라이딩 윈도 방식 구현
- `max_length`만큼 토큰을 자르고 `stride` 간격으로 이동하면서 학습 샘플 생성
- input보다 한 칸 뒤에서 시작하는 target 생성
- input과 target을 각각 Tensor로 변환하여 리스트에 저장

구현 자체는 제공된 주석에 따라 진행했으며, 코드 작성보다는 Dataset에서 생성한 토큰이 Embedding을 거쳐 모델의 입력으로 사용되는 과정을 이해하는 데 시간을 사용함.

### 오늘 확인한 shape와 수식

| 구분 | Shape |
| --- | --- |
| Dataset의 개별 input | `(T,)` |
| Dataset의 개별 target | `(T,)` |
| DataLoader의 input | `(B, T)` |
| DataLoader의 target | `(B, T)` |
| Token Embedding 가중치 | `(V, C)` |
| Token Embedding 출력 | `(B, T, C)` |
| Position Embedding 출력 | `(T, C)` |
| 최종 Embedding | `(B, T, C)` |

**손으로 확인한 예시**

```python
token_ids = [10, 11, 12, 13, 14]
max_length = 3
stride = 1

# 첫 번째 샘플
input  = [10, 11, 12]
target = [11, 12, 13]

# 두 번째 샘플
input  = [11, 12, 13]
target = [12, 13, 14]
```

**유지되어야 하는 조건**

- input과 target의 길이는 동일해야 함.
- target은 input보다 한 칸 뒤에서 시작해야 함.
- 마지막 샘플에서도 target을 구성할 토큰이 존재해야 함.
- Token Embedding과 Position Embedding을 더한 이후에도 `(B, T, C)`가 유지되어야 함.

### 막힌 지점과 해결 과정

**막힌 지점**

- Token Embedding과 Position Embedding이 구체적으로 어떤 값을 가지고 있는지 이해하기 어려웠음.
- Position Embedding은 `(T, C)`인데 Token Embedding과 더했을 때 왜 `(B, T, C)`가 유지되는지 바로 이해되지 않았음.
- 3차원 Tensor의 구조를 머릿속으로 그리기 어려웠음.

**확인 과정**

- Token Embedding과 Position Embedding 모두 학습 가능한 가중치 행렬이라는 점을 확인함.
- Token Embedding은 토큰 ID를 기준으로, Position Embedding은 위치 인덱스를 기준으로 가중치 벡터를 가져오는 방식임을 확인함.
- `(B, T, C)`를 `(T, C)` 행렬이 B개 쌓여 있는 구조로 생각하고, 각 행렬에 동일한 Position Embedding을 더하는 과정을 정리함.

**정리**

B를 종잇장의 개수, T와 C를 각 종이의 행과 열이라고 생각하니 Broadcasting을 이해하기 쉬웠음. Position Embedding을 각 종이에 더하더라도 종이의 개수와 행, 열의 개수는 변하지 않고 각 원소의 값만 달라짐.

### 참고 기록

| 출처 | 참고한 내용 | 확인 방법 |
| --- | --- | --- |
| dataset.py 제공 주석 | 슬라이딩 윈도 및 input, target 생성 | 작은 토큰 배열로 인덱스 확인 |
| ChatGPT | Embedding 가중치 및 Broadcasting | 작은 행렬과 시각화 자료를 통해 확인 |
| Transformer Explainer | Embedding에서 Attention으로 이어지는 과정 | 전체 모델 구조와 연결하여 정리 |


### 코드 없이 답할 질문들

**0. input과 target은 왜 한 칸 차이며, 같은 token의 위치는 어떻게 표현하는가?**
- **한 칸 차이 이유:** GPT는 현재 위치(t)까지의 토큰을 보고 바로 다음 토큰(t+1)을 예측하는 자기회귀(Next-token prediction) 모델이므로, target이 input보다 한 칸 뒤로 밀린 형태가 됨. 

- **같은 token의 위치 표현:** 데이터 배열 상에서는 target[i]와 input[i+1]처럼 인덱스 차이로 나타나며, 모델 내부적으로는 같은 토큰 ID라도 시퀀스 내 위치(인덱스)에 해당하는 위치 임베딩(Positional Embedding)을 토큰 임베딩에 더해 위치를 구분함.



**1. stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?**
- 인접한 두 윈도우 사이에 `max_length - stride`개만큼의 토큰이 겹치게 되며, 윈도우를 더 촘촘하게 이동하므로 생성되는 전체 학습 샘플(청크)의 수가 증가한다.


**2. Token Embedding과 Position Embedding은 각각 무엇을 표현하는가?**

Token Embedding과 Position Embedding은 모두 학습 가능한 가중치 행렬을 가지고 있으며, 특정 인덱스에 해당하는 벡터를 가져오는 방식으로 동작함.

### Token Embedding

- 각 Token ID에 대응하는 가중치 벡터를 통해 토큰 자체의 특징을 표현함.
- 동일한 Token ID는 문장이나 위치에 관계없이 동일한 Token Embedding 벡터를 가져옴.
- 가중치 행렬의 크기: `(V, C)`
- 출력 크기: `(B, T, C)`
  - B (Batch Size): 한 번에 처리하는 입력 시퀀스 개수
  - T (Sequence Length): 각 시퀀스의 토큰 개수
  - C (Embedding Dimension): 각 토큰을 표현하는 벡터의 차원, 즉 특징값 개수
  - V (Vocabulary Size): 전체 토큰 사전의 크기
![(B, T, C) 구조](day3_btc.png)

### Position Embedding

- 시퀀스 내 각 위치에 대응하는 가중치 벡터를 통해 위치 정보를 표현함.
- 어떤 토큰이 들어오더라도 같은 위치에 있다면 동일한 Position Embedding 벡터를 가져옴.
- 가중치 행렬의 크기: `(최대 시퀀스 길이, C)`
- 출력 크기: `(T, C)`
- Token Embedding에 더할 때 Broadcasting을 통해 모든 배치에 동일한 위치 벡터를 적용함.


### 두 Embedding의 결합

예를 들어 동일한 토큰이 서로 다른 위치에 존재한다면 Token Embedding은 같지만 Position Embedding은 다르므로 최종 Embedding도 달라짐.

반대로 서로 다른 토큰이 같은 위치에 존재한다면 Token Embedding은 다르지만 Position Embedding은 같음.

두 벡터를 더하는 방식이므로 최종 출력 크기는 `(B, T, C)`로 유지됨.
![Token + Position Embedding](day3_embedding.png)


### 가중치 학습

두 Embedding의 가중치는 처음에 무작위 값으로 초기화되며, GPT의 학습 과정에서 Loss를 기준으로 역전파와 Optimizer를 통해 업데이트됨.

Token ID나 위치 인덱스 자체를 학습하는 것이 아니라, 해당 토큰과 위치를 어떤 벡터로 표현해야 다음 토큰을 잘 예측할 수 있는지를 학습하는 것임.

### 정리

- Token Embedding: 이 토큰에는 어떤 가중치 벡터를 사용할 것인가?
- Position Embedding: 이 위치에는 어떤 가중치 벡터를 사용할 것인가?
- 최종 Embedding: 토큰 자체의 정보와 위치 정보가 결합된 벡터

최종 Embedding은 이후 Transformer Block의 입력으로 사용됨.
