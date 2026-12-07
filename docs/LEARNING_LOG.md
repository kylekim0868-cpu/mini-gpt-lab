# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 1 - 2026-12-02

### 오늘 학습한 내용

- 「밑바닥부터 만들면서 배우는 LLM」 교재: p.25 ~ p.40 1회 정독
- 3Blue1Brown, Large Language Models explained briefly 유투브 강의 시청
- 3Blue1Brown, Transformers, the tech behind LLMs (Deep Learning Chapter 5)
- Andrej Karpathy, Intro to Large Language Models 
- 

### 학습 중 이해가 어려운 부분

- X

### 참고 자료

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 「밑바닥부터 만들면서 배우는 LLM」 |  |  |
| 3Blue1Brown, Large Language Models explained briefly |  |  |
| 3Blue1Brown, Transformers, the tech behind LLMs (Deep Learning Chapter 5) |  |  |
| Andrej Karpathy, Intro to Large Language Models |  |  |

### 코드 및 교재 없이 답할 질문 3개

1. 사전 학습과 미세 튜닝은 각각 어떤 데이터로 무엇을 학습하는가?
    a. 사전 학습은 사람이 레이블링하지 않은 원시 데이터(웹, 온라인 논문, 책, 뉴스 등)로 학습한다. 반면, 미세 튜닝은 특정 목적에 맞는 데이터셋을 가지고 기존 모델을 해당 작업에 특화시킨다. 지도 미세 튜닝의 경우 정답이 포함된 데이터를 활용한다.
2. 레이블 없는 텍스트만으로 사전 학습할 수 있는 이유는 무엇인가?
    a. 원본 텍스트를 정답으로 구성하고 이를 다음 토큰에 올 확률을 구하기 때문이다? 자기지도학습의 과정을 거치기 때문이다. (X)
    a. 원본 텍스트에서 다음 토큰을 정답 레이블로 구성할 수 있기 때문이다. 다음 토큰을 예측하고 실제 정답 토큰과 비교하여 Loss를 계산하는 과정을 반복하는 자기지도학습의 과정을 거치기 때문에 사람이 직접 레이블링할 필요가 없다.
3. 인코더 기반 모델(BERT)과 디코더 기반 모델(GPT)은 무엇이 다른가?
    a. BERT는 나열된 토큰에서 일부 마스킹된 토큰을 다른 토큰과의 문맥을 파악하여 채우는데 목적이라면 GPT는 앞선 문맥만을 활용하여 다음 토큰을 예측하는 목적에 있다.
4. GPT는 다음 token 예측만 학습하는데 어떻게 긴 문장을 생성하는가?
    a. 자기회귀 생성(Autoagressive Generation) 과정을 거치기 때문이다. 이전에 생성한 토큰을 기존 입력에 추가하여 다음 토큰을 예측하는 과정이다.

# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day 2 - 2026-12-02

### 오늘 직접 구현한 것

- get_pair_counts() 함수
- merge_pair() 함수
- BPETokenizer.train() 함수


### 오늘 확인한 shape와 수식

- 입력/출력 shape:
    - get_pair_counts(): list[int] → dict[tuple[int, int], int]
    - merge_pair(): list[int] → list[int]
    - train(): 원본 문자열(str) → 학습된 BPETokenizer 객체
- 손으로 확인한 계산: 
    - Special Token ID: 0~3
    - Byte 값: 0~255(256개)
    - Byte Token ID: 4~259
    - Merge Token ID: 260부터 시작
    - vocab_size가 265라면 최대 5번 병합하고 260~264의 ID를 할당한다.
- 반드시 성립해야 하는 조건:
    - 인접한 Pair의 빈도를 계산할 때는 겹치는 Pair도 카운팅한다.
    - 실제 병합할 때 이미 병합에 사용된 Token은 다시 사용하지 않는다.
    - 원본 입력 리스트를 직접 수정하지 않는다.
    - 동일한 빈도의 Pair가 존재한다면 사전식 순서로 비교했을 때 작은 Pair를 선택한다.
    - 가장 높은 빈도수가 2 미만이면 병합을 중단한다.
    - 새로운 Merge Token을 생성하면 id_to_token, token_to_id, merges에 각각 필요한 정보를 기록한다.

### 막힌 지점과 해결 과정

#### 1. merges 자료구조 및 저장 방식

- 증상:

    ```python
    self.merges = []
    self.merges[best_pair] = new_id
    ```

    리스트로 선언한 `merges`에 튜플을 인덱스로 사용하면서 TypeError가 발생했다.

- 내가 세운 가설:

    리스트 대신 딕셔너리를 사용하는 것이 더 적합하지 않을까?
    동일한 Pair를 중복으로 저장할 필요가 없고 특정 Pair를 조회할 때도 딕셔너리가 더 효율적이기 때문이다.

- 시도 1:

    `encode()`에서 특정 Pair를 조회하는 것이 아니라 학습된 병합 규칙을 순서대로 적용한다면 딕셔너리의 O(1) 조회 성능이 필요하지 않다고 판단했다.
    기존 리스트 자료구조를 유지하고 다음과 같이 수정했다.

    ```python
    self.merges.append((best_pair, new_id))
    ```

- 시도 2:

    테스트 결과 병합 순서는 처음 세 번까지 일치했지만 `merges`에 저장된 데이터의 구조가 달랐다.

    ```python
    # 실제 결과 일부
    [((101, 101), 260), ((101, 102), 261)]

    # 테스트가 기대하는 결과 일부
    [(101, 101), (101, 102)]
    ```

- 해결 방법:

    이번 프로젝트에서는 새로운 Token ID까지 저장할 필요 없이 병합 대상인 Pair만 순서대로 저장하면 된다.

    ```python
    self.merges.append(best_pair)
    ```

    새로운 Token ID는 초기 Vocabulary의 크기와 병합 순서를 통해 계산할 수 있기 때문이다.

#### 2. train() 반복문의 종료 조건

- 증상:

    ```text
    ValueError: max() iterable argument is empty
    ```

- 원인:

    Vocabulary가 목표 크기에 도달하지 않았더라도 병합을 반복하는 과정에서 Token이 하나만 남으면 인접한 Pair가 존재하지 않는다.
    이때 `counts`가 빈 딕셔너리임에도 `max()`를 호출하면 오류가 발생한다.

- 시도 1:

    `max()`를 호출하기 전에 `counts`가 비어 있는지 확인하는 조건을 추가한다.

    ```python
    if not counts:
        break
    ```

- 시도 2:

    테스트에서 기대하는 병합 횟수는 3번이었지만 실제로는 7번의 병합이 이루어졌다.

    가장 높은 빈도수가 2 미만일 때 병합을 종료해야 한다는 조건이 빠져 있었다.

    ```python
    if counts[best_pair] < 2:
        break
    ```

- 해결 또는 다음 확인 항목:

    - 목표 Vocabulary 크기에 도달했는가?
    - 병합할 Pair가 존재하는가?
    - 가장 높은 빈도수가 2 이상인가?
    - 빈도수가 같을 때 작은 Pair를 우선적으로 선택하는가?

    위 조건에 맞게 동작하는지 확인해야 한다.

#### 3. id_to_token에는 존재하지만 token_to_id에는 존재하지 않는 문제

- 증상:

    ```python
    assert t.token_to_id[b"aaab"] == 262
    ```

    ```text
    KeyError: b'aaab'
    ```

- 원인:

    `id_to_token`에서 260, 261, 262에 해당하는 bytes를 검증하는 테스트는 통과했다.
    하지만 `token_to_id`에서는 `b"aaab"`를 Key로 조회할 수 없었다.

    두 딕셔너리는 서로 반대 방향으로 조회하기 위한 독립적인 자료구조다.
    한쪽에 데이터를 등록한다고 해서 다른 쪽에도 자동으로 등록되는 것은 아니다.

- 해결 또는 다음 확인 항목:

    `train()`에서 새로운 Merge Token을 생성할 때 `id_to_token`뿐만 아니라 `token_to_id`에도 bytes와 Token ID의 매핑 관계를 등록해야 한다.
    전체 테스트를 모두 통과.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
|  |  |pytest tests/test_bpe.py -k TestGetPairCounts -v로 단위 테스트 통과|
|  |  |pytest tests/test_bpe.py -k TestMergePair -v로 단위 테스트 통과|

### 코드 없이 답할 질문 3개

1. [1, 2, 2, 2, 3]처럼 같은 값이 연속될 때 pair (2, 2)는 몇 번 세어야 하나요? 중복 Pair도 카운팅한다. 2번
2. 입력 길이가 0이나 1이면 결과는 무엇이어야 하나요? 빈 값
3. [2, 2, 2]에서 pair (2, 2)를 병합하면 결과는 무엇이고, 왜 그런가요? [10, 2]. 병합하는데 쓰인 토큰은 다시 재사용되지 않기 때문이다.
4. 입력 리스트를 직접 수정하면 어떤 문제가 생기나요? 입력 리스트를 직접 수정하면 원본 데이터가 변경된다. 이후 다른 함수에서 동일한 리스트를 재사용할 경우 변경된 데이터를 참조하게 되어 의도하지 않은 결과가 발생할 수 있다.
5. 왜 `encode()`에서는 새로운 문자열의 빈도수를 기준으로 병합 규칙을 다시 학습하지 않는가?
    a. `train()`에서 기록한 `merges`의 병합 순서를 따라야 일관된 Tokenization을 할 수 있기 때문이다.
    또한 임의로 새로운 Token ID를 생성하면 이미 학습된 모델의 Embedding Table에 해당 ID가 존재하지 않을 수 있다. 이 경우 대응하는 벡터를 조회할 수 없어 모델의 입력으로 정상적으로 처리할 수 없다.
6. `merges`에 새로운 Token ID를 별도로 저장하지 않아도 되는 이유는 무엇인가?
    a. 초기 Vocabulary의 크기는 260이고 새로운 Token ID는 병합 순서에 따라 하나씩 증가하기 때문이다.
    따라서 `merges` 리스트의 인덱스에 초기 Vocabulary의 크기인 260을 더하면 새로운 Token ID를 구할 수 있다.

## Day 3 - 2026-12-03

### 오늘 직접 구현한 것

- GPTDatasetV1.__init__()의 Sliding Window 로직
- Input과 Target을 Tensor로 변환하여 Dataset에 저장


### 오늘 확인한 shape와 수식

- 입력/출력 shape:
    - Token ID 시퀀스: list[int]
    - Dataset의 개별 Input과 Target: (T,)
    - DataLoader의 Input과 Target Batch: (B, T)
    - Token Embedding: (B, T, C)
    - Position Index: (T,)
    - Positional Embedding: (T, C)
    - 최종 Input Embedding: (B, T, C)

- 손으로 확인한 계산:
    - B(Batch Size): 8
    - T(Sequence Length): 32
    - C(Embedding Dimension): 128
    - 전체 벡터 개수: 8 × 32 = 256개
    - 하나의 벡터 차원: 128
    - Tensor의 ndim: 3
    - 전체 실수 원소 개수: 8 × 32 × 128 = 32,768개

- 반드시 성립해야 하는 조건:
    - Input과 Target의 길이는 동일해야 한다.
    - Target은 Input보다 한 칸 뒤의 Token으로 구성한다.
    - 하나의 학습 샘플을 생성하려면 원본 Token이 최소 max_length + 1개 필요하다.
    - Dataset의 동일한 인덱스에 존재하는 Input과 Target이 하나의 학습 샘플을 구성해야 한다.
    - Batch 내부의 서로 다른 학습 샘플은 독립적으로 문맥을 처리해야 한다.
    - Token Embedding과 Positional Embedding의 벡터 차원은 동일해야 한다.
    - 같은 Token ID는 동일한 Token Embedding을 조회하고, 같은 위치 인덱스는 동일한 Positional Embedding을 조회한다.


### 막힌 지점과 해결 과정

#### 1. Sliding Window의 순회 종료 조건

- 증상:

    ```python
    for i in range(0, len(token_ids)-max_length, stride):
    ```

    왜 전체 Token 개수에서 max_length를 뺀 값이 순회 종료 조건이 되는지 이해하기 어려웠다.

- 내가 세운 가설:

    stride에 따라 순회 횟수가 달라지는데 종료 조건에도 stride가 반영되어야 하지 않을까?

- 시도 1:

    다음과 같은 Token 시퀀스에서 직접 Input과 Target을 구해봤다.

    ```python
    token_ids = [1, 2, 3, 4, 5]
    max_length = 3
    stride = 1
    ```

    ```text
    i = 0
    Input  = [1, 2, 3]
    Target = [2, 3, 4]

    i = 1
    Input  = [2, 3, 4]
    Target = [3, 4, 5]

    i = 2
    Input  = [3, 4, 5]
    Target = [4, 5]
    ```

    i가 2인 경우 Input은 정상적으로 생성할 수 있지만 Target의 Token이 부족하다.

- 시도 2:

    range의 종료 값은 실제 순회에 포함되지 않는다는 것을 확인했다.

    ```python
    range(0, 2, 1)  # 0, 1
    range(0, 2, 2)  # 0
    ```

    종료 조건은 동일하지만 stride에 따라 실제 순회 횟수가 달라진다.

- 해결 또는 다음 확인 항목:
    Input과 Target을 한 쌍으로 생성하기 위해서는 원본 Token이 max_length + 1개 필요하다.
    stride는 Window의 시작 위치를 결정하고 max_length는 Window에서 가져올 Token의 개수를 결정한다.
    순회 횟수를 직접 계산하여 반복문을 작성하는 방식은 아직 충분히 이해하지 못했다. 추후 Python 문법을 복습하면서 다시 확인하기로 했다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 2.6 | Sliding Window와 Input, Target 생성 | GPTDatasetV1.__init__() 구현 |
| 교재 2.7 | Token Embedding과 벡터의 차원 | Shape과 벡터 개수를 손으로 계산 |
| 교재 2.8 | 절대 위치와 상대 위치 임베딩 | 문장 내 Token 위치 및 상대 거리 비교 |
| AI | 반복문 종료 조건, 슬라이싱, Tensor 저장 방식 | 단계별 질문을 통해 직접 코드 작성 및 수정 |
| AI | Batch, Embedding Shape, Broadcasting | 예시를 통한 연산 흐름 확인 |

테스트 명령어:

```bash
pytest tests/test_dataset.py -v
python tools/selfcheck.py --day 3
```

Dataset 핵심 로직 구현 완료. 실제 테스트 통과 여부는 미확인.


### 코드 없이 답할 질문 3개

1. **input과 target이 한 칸 차이인 이유는 무엇인가?**

   GPT는 현재 Token까지의 문맥을 기반으로 다음 Token을 예측하는 모델이기 때문이다.

   - 원본 Token 시퀀스에서 정답을 생성한다. (Self-Supervised Learning)
   - 하나의 Input에서 여러 위치의 다음 Token 예측을 동시에 학습할 수 있다.
   - Causal Masking을 통해 미래 Token의 참조를 제한한다.

2. **stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?**

   stride가 작아질수록 일반적으로 샘플 수와 중복되는 Token의 수가 증가한다.

   - 장점: 동일한 Token을 다양한 문맥에서 학습할 수 있다.
   - 단점: 중복 연산과 전체 학습 비용이 증가한다.

   **데이터 활용도와 연산 비용 사이에 Trade-off가 존재한다.**

3. **token embedding과 position embedding은 각각 무엇을 표현하는가?**

   - Token Embedding: Token ID를 기준으로 벡터를 조회하여 Token의 특성을 표현한다.
   - Absolute Positional Embedding: 위치 인덱스를 기준으로 벡터를 조회하여 Token의 위치를 표현한다.

   두 Embedding은 무작위로 초기화되며, 학습 과정에서 값이 갱신된다.
   원소별 덧셈을 통해 벡터의 차원을 유지하면서 Token 정보와 위치 정보를 결합한다.

## Day 4 - 2026-12-04

### 오늘 직접 구현한 것

- `scaled_dot_product_attention()`의 핵심 연산
- Query와 Key의 행렬곱을 통한 Attention Score 계산
- 외부에서 전달받은 Causal Mask 적용
- Scaling과 Softmax를 통한 Attention Weight 계산
- Dropout 적용 여부에 따른 가중치 처리
- Attention Weight와 Value의 행렬곱을 통한 Context Vector 계산


### 오늘 확인한 shape와 수식

- 입력/출력 shape:
    - Causal Mask: (T, T)
    - Attention Weight: (B, T, T)

- 손으로 확인한 계산:
    - Query: (4, 6, 3) @ (3, 2) = (4, 6, 2)
    - Attention Score: (4, 6, 2) @ (4, 2, 6) = (4, 6, 6)
    - Context Vector: (4, 6, 6) @ (4, 6, 2) = (4, 6, 2)

- 반드시 성립해야 하는 조건:
    - Query와 Key의 마지막 벡터 차원은 동일해야 한다.
    - Attention Score를 계산할 때 배치를 제외한 Key의 마지막 두 축만 전치해야 한다.
    - Scaling은 Token 개수가 아닌 Key 벡터 차원의 제곱근을 기준으로 수행해야 한다.
    - Softmax는 항상 마지막 축을 기준으로 수행해야 한다.
    - Causal Masking을 적용하면 미래 Token의 Attention Weight는 0이어야 한다.
    - Dropout 적용 이전 Attention Weight의 각 행의 합은 1이어야 한다.
    - Context Vector는 Attention Weight와 Value의 행렬곱으로 계산해야 한다.
    - Dropout이 전달되면 Context Vector 계산에 적용하되, 반환하는 Attention Weight는 Dropout 적용 이전의 값이어야 한다.
    - Batch와 Head의 개수에 의존하지 않고 마지막 두 축을 기준으로 연산해야 한다.


### 막힌 지점과 해결 과정

#### 1. Q, K, V를 독립적인 가중치 행렬로 분리하는 이유

- 증상:
    동일한 Input Embedding을 사용하는데 왜 굳이 세 개의 가중치 행렬을 만들어 Query, Key, Value로 분리하는지 이해하기 어려웠다.
    특히 Q와 K를 통해 Token 간의 관련성을 계산했는데, 왜 기존 Input Embedding이 아닌 Value를 사용하여 Context Vector를 계산하는지 헷갈렸다.
- 내가 세운 가설:
    Backward 과정에서 각각의 가중치 행렬을 독립적으로 업데이트하기 위해 분리한 것이 아닐까?
- 시도 1:
    Wq, Wk, Wv 중 Wv만 변경했을 때 어떤 연산 결과가 달라지는지 생각해 봤다.
    - Query, Key: 변화 없음
    - Attention Score: 변화 없음
    - Attention Weight: 변화 없음
    - Value: 변경 가능
    - Context Vector: 변경 가능
- 해결 또는 다음 확인 항목:
    Q와 K는 각 Token의 정보를 얼마나 참조할 것인지 결정하고, V는 실제로 전달할 정보의 벡터 표현을 담당한다.
    세 가중치 행렬은 서로 다른 역할에 적합한 벡터 표현을 학습하기 위해 분리되어 있으며, 동일한 모델의 Loss를 줄이는 방향으로 업데이트된다.
    **얼마나 참조할 것인가와 어떤 정보를 전달할 것인가를 분리하여 생각해야 한다.**
    각각의 역할은 구분했지만 복기 과정에서도 Value와 Context Vector의 관계를 반복해서 혼동했다. 추후 실제 모델의 학습 과정과 연결하여 다시 확인하기로 했다.


#### 2. 가중치 파라미터와 Attention Weight의 차이

- 증상:
    Attention Weight도 가중치인데 왜 Backward 과정에서 직접 업데이트하지 않는지 이해하기 어려웠다.
- 원인:
    학습 가능한 가중치 파라미터와 Forward 과정에서 계산되는 중간 결과를 구분하지 못했다.
- 해결:
    Wq, Wk, Wv는 Optimizer가 직접 갱신하는 학습 가능한 파라미터다.
    Attention Weight는 입력과 가중치 파라미터를 기반으로 Forward 과정에서 계산되는 중간 결과다. 역전파 과정에서 Gradient가 계산될 수 있지만 Optimizer가 직접 갱신하지 않는다.
    동일한 가중치 파라미터를 사용하더라도 입력 시퀀스가 달라지면 Q와 K가 달라지고 Attention Weight도 달라질 수 있다.

#### 3. Attention Score를 Key 벡터 차원의 제곱근으로 나누는 이유

- 증상:
    Softmax를 적용하면 어차피 각 행의 합이 1이 되는데, 왜 Scaling이 별도로 필요한지 이해하기 어려웠다.
- 시도 1:
    Attention Score의 상대적인 차이에 따른 Softmax 결과를 비교했다.
    ```text
    [1, 2, 3]
    -> [0.0900, 0.2447, 0.6652]
    [10, 20, 30]
    -> [0.0000, 0.0000, 1.0000]
    ```
    Score 간의 차이가 커지면 Softmax의 출력값이 0 또는 1에 가까워지는 것을 확인했다.
    반대로 모든 Score에 동일한 값을 더하면 Softmax의 결과는 달라지지 않는다.
    ```text
    Softmax([1, 2, 3])
    = Softmax([101, 102, 103])
    ```
    단순히 Score의 절대적인 크기가 아니라 Score 간의 상대적인 차이가 중요하다는 것을 확인했다.

- 시도 2:
    Gradient의 크기가 가중치 업데이트에 어떤 영향을 미치는지 확인했다.
    SGD의 가중치 갱신 수식:
    ```text
    W_new = W - learning_rate * Gradient
    ```
    Gradient의 크기가 작아지면 동일한 Learning Rate에서 가중치의 갱신량도 작아진다.
    이전 MNIST 학습에서 가중치 업데이트 과정까지 충분히 학습하지 못했기 때문에 이번에 기본적인 갱신 원리를 다시 확인했다.
- 해결 또는 다음 확인 항목:

    Q와 K의 각 성분이 독립적이고 평균 0, 분산 1이라고 가정하면 벡터 차원이 증가할수록 내적 결과의 분산도 증가한다.
    Attention Score 간의 차이가 커지면 Softmax의 포화 현상이 발생할 수 있고, 역전파 과정에서 Gradient의 크기가 작아져 학습이 느려질 수 있다.
    이를 완화하기 위해 Key 벡터 차원의 제곱근으로 Attention Score를 나눈다.
    ```python
    d_k = keys.shape[-1]
    scaled_scores = attn_scores / d_k**0.5
    ```
    **Scaling은 단순히 Score의 크기를 줄이기 위한 것이 아니라 안정적인 학습을 위한 연산이다.**
    분산이 벡터 차원에 비례하는 수학적 증명은 추후 확인하기로 했다.


### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.3 | Attention Score, Weight, Context Vector | 내적과 가중합을 손으로 계산 |
| 교재 3.4.1 | Q, K, V와 학습 가능한 가중치 행렬 | 각 가중치 행렬의 변경에 따른 연산 결과 비교 |
| 교재 3.4.1 | Scaled Dot-Product Attention | Score 차이에 따른 Softmax 결과 비교 |
| 교재 3.5.1 | Causal Masking과 정보 누수 | 마스킹 전후의 Weight와 행의 합 비교 |
| AI | Training, Inference, Forward, Backward의 관계 | 학습과 추론 과정의 정보 참조 조건 비교 |
| AI | 다차원 Tensor의 전치와 행렬곱 | 3차원, 4차원 Tensor의 Shape를 손으로 계산 |
| AI | Mask Broadcasting과 함수 명세 | Mask 전달 및 None 처리 로직 수정 |
| AI | Dropout과 Inverted Dropout | Dropout 전후 Attention Weight 계산 및 코드 작성 |

테스트 명령어:

```bash
python tools/selfcheck.py --day 4
```

### 코드 없이 답할 질문 3개

1. **왜 Query, Key, Value를 서로 다른 가중치 행렬로 분리하는가?**

    각 Token의 정보를 얼마나 참조할 것인지와 실제로 어떤 벡터 표현을 전달할 것인지를 분리하여 학습하기 위해서다.

    - Query, Key: Token 간의 관련성을 계산한다.
    - Attention Score: Q와 K의 내적 결과다.
    - Attention Weight: 각 Token의 정보를 참조하는 비중이다.
    - Value: Context Vector에 전달할 정보의 벡터 표현이다.
    - Context Vector: Attention Weight를 기준으로 Value를 가중합한 결과다.

    세 가중치 행렬은 각각 Gradient가 계산되지만 동일한 모델의 Loss를 줄이는 방향으로 학습된다.

    **Q와 K는 얼마나 참조할 것인지를, V는 어떤 정보를 전달할 것인지를 결정하는 데 사용된다.**


2. **왜 Attention Score를 Key 벡터 차원의 제곱근으로 나누는가?**

    벡터 차원이 증가할수록 일정한 가정하에서 Attention Score의 분산이 커지고 Score 간의 차이가 커질 가능성이 높아진다.

    - Score 간의 차이 증가
    - Softmax의 출력값이 0 또는 1에 가까워지는 포화 현상 발생
    - Softmax를 통과하는 Gradient의 크기 감소
    - 가중치 갱신량 감소
    - 학습 속도 저하 가능성

    Scaling을 통해 이러한 문제를 완화할 수 있다.

    **Attention Score의 절대적인 크기보다 Score 간의 상대적인 차이가 중요하다.**


3. **왜 Causal Masking이 필요하며 Softmax 이전에 -inf를 사용하는가?**
    - Softmax 이전에 Attention Score를 -inf로 변경하면 지수 함수의 결과가 0이 된다. 따라서 미래 Token의 Attention Weight를 0으로 만들면서 각 행의 합을 1로 유지할 수 있다.
    - **Causal Masking은 미래 Token을 입력에서 제거하는 것이 아니라 Attention 연산에서 미래 정보의 참조를 차단하는 것이다.**


## Day 5 - 2026-12-05

### 오늘 직접 구현한 것

- MultiHeadAttention.forward()
- Day 4에서 구현한 scaled_dot_product_attention() 재사용
- Q, K, V의 Head 분리 및 결합
- Causal Mask 활성화 및 비활성화 처리
- Output Projection을 통한 Head 간 정보 결합

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Input: (B, T, d_in)
  - Q, K, V: (B, T, d_out)
  - Head 분리: (B, T, H, D)
  - transpose: (B, H, T, D)
  - Attention Score: (B, H, T, T)
  - Context Vector: (B, H, T, D)
  - Head 결합: (B, T, d_out)
  - Output Projection: (B, T, d_out)

- 손으로 확인한 계산:
  - d_out=128, num_heads=4 → head_dim=32
  - d_out=128, num_heads=8 → head_dim=16
  - 전체 출력 차원이 고정되면 Head 개수가 증가해도 QKV 파라미터 수는 동일하다.
  - (4, 8, 10, 8) @ (4, 8, 8, 10) → (4, 8, 10, 10)

- 반드시 성립해야 하는 조건:
  - d_out % num_heads == 0
  - head_dim * num_heads == d_out
  - Causal Mask 활성화 시 미래 Token의 Attention Weight는 0이다.
  - 미래 Token을 변경해도 과거 Token의 출력은 변하지 않아야 한다.
  - Head 결합 시 동일한 Token의 Context Vector끼리 결합해야 한다.

### 막힌 지점과 해결 과정

#### 1. Head 개수가 증가하면 파라미터 수도 증가할까?

- 내가 세운 가설:
  - Head가 많아지면 각각의 가중치 행렬이 필요하기 때문에 파라미터 수도 증가한다고 생각했다.
- 확인 과정:
  - d_out을 128로 고정하고 Head 개수를 4, 8, 16으로 변경하여 파라미터 수를 계산했다.
- 해결:
  - 전체 출력 차원이 고정되어 있다면 Head 개수가 증가할수록 head_dim이 감소한다.
  - QKV의 전체 파라미터 수는 동일하다.
  - 이미 계산된 Single-Head Attention을 나누는 것이 아니라 QKV Projection 결과를 분할하는 것이다.

#### 2. transpose(), contiguous(), view()의 차이

- 의문:
  - transpose()로 축을 변경했는데 왜 contiguous()를 추가로 사용해야 할까?
  - 메모리 복사 비용이 발생하는데도 사용하는 이유는 무엇일까?
- 확인 과정:
  - transpose() 전후의 논리적 구조와 실제 데이터 저장 순서를 비교했다.
  - Stride를 통해 Tensor가 메모리에 접근하는 방식을 이해했다.
- 해결:
  - transpose()는 실제 데이터를 복사하지 않고 축의 위치와 접근 방식을 변경한다.
  - contiguous()는 필요한 경우 논리적 순서에 맞게 데이터를 복사하여 재배치한다.
  - view()는 데이터를 복사하지 않고 Shape를 변경하기 때문에 기존 Stride와 호환되지 않으면 오류가 발생한다.

#### 3. Causal Mask 비활성화 테스트 실패

- 증상:
  - test_mask_off_sees_future 실패
- 원인:
  - causal_mask=False인 경우에도 self.mask를 전달했다.
- 해결 방법:
  - causal_mask=False인 경우 None을 전달하도록 수정한다.
  - Day 4의 Attention 함수에서 마스킹 연산을 생략하도록 한다.

#### 4. Shape는 정상인데 Causality 테스트가 실패했다.

- 증상:
  - test_changing_future_does_not_change_past 실패
- 원인:
  - Attention 연산 이후 (B, H, T, D) 상태에서 transpose() 없이 view()를 사용했다.
  - 최종 Shape는 정상적으로 만들어졌지만 서로 다른 Token의 Context Vector가 섞였다.
- 해결 방법:
  - transpose(1, 2)로 (B, T, H, D) 구조를 만든다.
  - contiguous().view()를 통해 동일한 Token의 Head 정보를 결합한다.
- 알게 된 점:
  - Causal Mask가 정상적으로 적용되어도 이후 연산에서 미래 정보가 섞일 수 있다.
  - Shape가 정확하다는 것이 데이터 배치와 연산 결과의 정확성을 보장하지는 않는다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 3.6.1 | Head별 독립적인 Attention 연산 | Head별 파라미터 수 계산 |
| 교재 3.6.2 | Batched Multi-Head Attention | Forward 과정의 Shape 추적 |
| AI | transpose, contiguous, view, stride | 설명용 Tensor의 데이터 배치 비교 |
| AI | Causality 테스트 실패 원인 | 작성한 forward() 코드와 실패 테스트 비교 |

### 코드 없이 답할 질문 3개

1. Day 4의 Attention 함수를 Head마다 반복 호출하지 않아도 되는 이유는 무엇인가?
2. transpose() 없이 Head를 결합하면 왜 Causal Mask가 정상이어도 Causality가 깨질 수 있는가?
3. Output Projection은 Head를 단순히 결합하는 것과 무엇이 다른가?
