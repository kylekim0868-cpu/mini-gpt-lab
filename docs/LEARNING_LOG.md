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

## Day 6 - 2026-12-07

### 오늘 직접 구현한 것

- LayerNorm.forward()
- FeedForward.forward()
- nn.Sequential을 활용한 Linear, GELU, Linear 연결
- 기존 MultiHeadAttention과 LayerNorm, FeedForward를 활용한 Transformer Block 통합 학습

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Input: (B, T, D)
  - Mean: (B, T, 1)
  - Variance: (B, T, 1)
  - Scale: (D,)
  - Shift: (D,)
  - LayerNorm Output: (B, T, D)
  - Multi-Head Attention Output: (B, T, D)
  - FFN 첫 번째 Linear: (B, T, 4D)
  - GELU: (B, T, 4D)
  - FFN 두 번째 Linear: (B, T, D)
  - Residual Connection: (B, T, D)
  - Transformer Block Output: (B, T, D)

- 손으로 확인한 계산:
  - 입력 벡터 [10, 20, 30]의 평균은 20, 분산은 약 66.67이다.
  - 평균을 빼면 [-10, 0, 10]이 되지만 분산은 변하지 않는다.
  - 표준편차로 나누면 약 [-1.225, 0, 1.225]가 된다.
  - LayerNorm: (x - mean) / sqrt(var + eps)
  - LayerNorm Output: scale × x_norm + shift
  - emb_dim=128 → LayerNorm 파라미터 수: 128 × 2 = 256
  - 독립적인 LayerNorm 2개 → 파라미터 수: 512
  - nn.Linear(4, 16) → Weight: (16, 4), Bias: (16,), 전체 파라미터 수: 80
  - FFN: 128 → 512 → 128
  - Residual Connection Forward: y = x + F(x)
  - Residual Connection Backward(스칼라 기준): dx = dout × (1 + F'(x))
  - dout=10, Local Gradient=0.1 → 일반 연결의 dx=1, Residual Connection의 dx=11

- 반드시 성립해야 하는 조건:
  - LayerNorm은 각 토큰의 마지막 차원인 Feature를 기준으로 평균과 분산을 계산해야 한다.
  - 정규화 직후의 평균은 약 0이며, 분산은 epsilon에 비해 입력 분산이 충분히 큰 경우 약 1이어야 한다.
  - LayerNorm의 입력과 출력 Shape는 동일해야 한다.
  - scale과 shift는 Embedding Dimension만큼 존재하며 모든 배치와 토큰에서 공유해야 한다.
  - FFN은 각 토큰의 표현을 독립적으로 가공해야 한다.
  - FFN의 최종 출력 차원은 기존 Embedding Dimension과 동일해야 한다.
  - Residual Connection에서 기존 입력과 변환 결과는 동일한 Shape를 가져야 한다.
  - 신경망 연산 경로의 출력이 0이라면 Residual Connection의 출력은 기존 입력과 동일해야 한다.
  - Transformer Block의 입력과 출력 Shape는 동일해야 한다.
  - 미래 Token을 변경해도 과거 Token의 출력은 변하지 않아야 한다.

### 막힌 지점과 해결 과정

#### 1. LayerNorm은 왜 신경망의 학습을 안정화할까?

- 내가 세운 가설:
  - 정규화는 가중치의 업데이트 크기를 조절하거나 학습률을 높이기 위한 작업이라고 생각했다.
- 확인 과정:
  - Gradient와 Chain Rule의 개념을 다시 복기했다.
  - 스칼라 연산에서 dW = dout × x, dx = dout × W의 관계를 확인했다.
  - 동일한 dout을 전달받더라도 입력값의 크기에 따라 dW의 크기가 달라질 수 있다는 것을 확인했다.
- 해결:
  - LayerNorm은 가중치나 학습률을 직접 변경하는 작업이 아니다.
  - 입력값의 분포를 조절하여 이후 신경망 연산과 역전파가 안정적으로 이루어지도록 돕는다.

#### 2. 평균을 뺐는데 왜 표준편차로 나누어야 할까?

- 의문:
  - 평균을 0으로 맞췄다면 이미 정규화가 이루어진 것이 아닐까?
  - 분산을 별도로 계산하는 이유는 무엇일까?
- 확인 과정:
  - [10, 20, 30]에서 평균인 20을 빼면 [-10, 0, 10]이 된다.
  - 평균은 0이 되었지만 분산은 약 66.67로 동일하다.
  - 표준편차로 나누면 약 [-1.225, 0, 1.225]가 된다.
- 해결:
  - 평균을 빼는 것은 분포의 중심을 이동시키는 작업이다.
  - 표준편차로 나누는 것은 값들이 평균으로부터 퍼져 있는 정도를 조절하는 작업이다.
  - 두 연산의 목적이 다르다.

#### 3. 정규화 이후 왜 scale과 shift를 다시 적용할까?

- 내가 세운 가설:
  - 값이 0인 경우에도 학습할 수 있도록 돕기 위한 파라미터라고 생각했다.
- 확인 과정:
  - 정규화된 벡터에 서로 다른 scale과 shift를 적용했을 때 표현이 어떻게 달라지는지 비교했다.
  - scale을 1, shift를 0으로 초기화하는 이유를 확인했다.
- 해결:
  - 정규화된 분포가 항상 신경망에 필요한 표현은 아니다.
  - scale과 shift를 사용하여 각 Feature의 크기와 위치를 학습 가능한 형태로 조절한다.
  - scale을 1, shift를 0으로 초기화하면 학습 초기에는 정규화된 표현이 변하지 않는다.

#### 4. LayerNorm의 파라미터는 왜 Feature 개수만큼만 존재할까?

- 의문:
  - 배치와 토큰의 개수가 증가하면 scale과 shift의 파라미터 수도 증가하는 것일까?
  - Transformer Block에서 LayerNorm을 두 번 사용한다면 하나의 객체를 재사용해도 되지 않을까?
- 확인 과정:
  - 입력 Shape가 (8, 32, 128)일 때 scale과 shift의 Shape를 비교했다.
  - LayerNorm 객체 하나를 두 번 사용하는 경우와 별도의 객체 두 개를 사용하는 경우의 파라미터 수를 비교했다.
- 해결:
  - 평균과 분산은 각 토큰마다 독립적으로 계산한다.
  - scale과 shift는 모든 배치와 토큰에서 동일한 파라미터를 공유한다.
  - 역전파 과정에서는 공유된 파라미터에 대한 Gradient를 합산한다.
  - 별도의 LayerNorm을 생성하면 Attention과 FFN에 적합한 파라미터를 각각 독립적으로 학습할 수 있다.

#### 5. scale과 shift 적용 과정에서의 연산 오류

- 증상:
  - self.scale(x), self.shift(x)와 같이 파라미터를 함수처럼 호출했다.
- 원인:
  - nn.Parameter와 nn.Module의 역할을 구분하지 못했다.
- 해결 방법:
  - scale과 shift를 학습 가능한 Tensor로 정의한다.
  - 정규화된 Tensor에 원소별 곱셈과 덧셈을 적용한다.
  - x_norm × self.scale + self.shift 형태로 수정한다.
- 수정 후 검증:
  - LayerNorm 단위 테스트 4개 통과.

#### 6. ReLU와 비교했을 때 GELU의 장점은 무엇일까?

- 의문:
  - 활성화 함수가 부드럽다는 것은 어떤 의미일까?
  - 부드러운 활성화 함수가 Gradient에 어떤 영향을 줄까?
- 확인 과정:
  - ReLU의 음수 영역에서는 Local Gradient가 0이라는 것을 확인했다.
  - GELU는 미분값이 연속적이며 음수 영역에서도 Gradient가 전달될 수 있다는 것을 확인했다.
  - 활성화 함수를 적용하지 않고 Linear 연산만 반복하는 경우를 손으로 계산했다.
- 해결:
  - Linear 연산만 반복하면 여러 아핀 변환을 하나의 변환으로 합칠 수 있다.
  - GELU는 비선형성을 부여하여 복잡한 관계를 학습할 수 있도록 한다.
  - ReLU와 달리 음수 영역 전체의 Gradient가 0인 것은 아니다.

#### 7. FFN은 왜 차원을 4배로 확장했다가 다시 축소할까?

- 의문:
  - 차원을 증가시키면 새로운 문맥 정보가 추가되는 것일까?
  - 벡터 개수가 증가하면 Linear의 파라미터 수도 증가하는 것일까?
- 확인 과정:
  - nn.Linear(4, 16)의 Weight와 Bias Shape를 계산했다.
  - 입력 토큰 개수와 Linear의 파라미터 수의 관계를 확인했다.
  - Attention과 FFN에서 토큰 정보가 가공되는 방식의 차이를 비교했다.
- 해결:
  - FFN은 새로운 외부 정보를 추가하는 것이 아니라 기존 토큰 표현을 비선형적으로 가공한다.
  - 은닉 차원을 확장하여 더 다양한 특징을 표현할 수 있도록 한다.
  - 모든 토큰에서 동일한 Linear 파라미터를 공유하므로 토큰 개수가 증가해도 파라미터 수는 변하지 않는다.
  - 다시 기존 차원으로 축소해야 Residual Connection에서 원소별 덧셈을 수행할 수 있다.

#### 8. FeedForward에서 모듈을 순차적으로 연결하는 방법

- 증상:
  - self.layers에 Linear와 GELU 모듈을 반복해서 대입했다.
  - __init__()에서 연산 결과를 반환하려 했다.
- 원인:
  - 모듈을 초기화하는 과정과 실제 연산을 수행하는 과정을 구분하지 못했다.
  - 동일한 변수에 모듈을 반복해서 대입하면 기존 모듈이 유지되지 않는다.
- 해결 방법:
  - nn.Sequential을 사용하여 Linear, GELU, Linear를 순차적으로 연결한다.
  - __init__()에서는 모듈을 초기화한다.
  - forward()에서 self.layers(x)의 결과를 반환한다.
- 수정 후 검증:
  - FeedForward 단위 테스트 4개 통과.

#### 9. Residual Connection에서 왜 Local Gradient에 1이 추가될까?

- 내가 세운 가설:
  - Forward에서 기존 입력값 x를 더하기 때문에 Backward에서도 x를 더하는 것이라고 생각했다.
  - Local Gradient와 이전 층으로 전달되는 dx를 구분하지 못했다.
- 확인 과정:
  - y = 0.1x와 y = x의 Local Gradient를 각각 계산했다.
  - y = x에서는 입력값이 1 증가하면 출력값도 1 증가하기 때문에 Local Gradient가 1이다.
  - dout=10인 경우 두 경로의 dx를 각각 계산했다.
  - 신경망 연산 경로: 10 × 0.1 = 1
  - Shortcut 경로: 10 × 1 = 10
  - 두 경로의 Gradient를 합산하면 dx=11이다.
- 해결:
  - Forward에서 전달되는 값은 기존 입력값 x이다.
  - Backward에서는 전달받은 dout에 Shortcut 경로의 Local Gradient인 1을 곱한다.
  - 두 경로가 동일한 입력값에서 출발하기 때문에 역전파 과정에서 각 경로의 Gradient를 합산한다.
- 알게 된 점:
  - Residual Connection은 소실된 Gradient를 복구하는 것이 아니다.
  - Gradient가 소실될 수 있는 신경망 연산을 우회하는 경로를 제공하는 것이다.

#### 10. 깊은 신경망에서 Residual Connection이 필요한 이유

- 의문:
  - Gradient가 0에 가까워진다는 것이 신경망의 학습과 어떤 관계가 있을까?
- 확인 과정:
  - Local Gradient가 0.1인 층을 3개 연속해서 통과하는 경우를 비교했다.
  - 일반 연결: 10 → 1 → 0.1 → 0.01
  - Residual Connection: 10 → 11 → 12.1 → 13.31
  - 신경망 연산 경로의 Local Gradient가 0일 때도 Shortcut 경로를 통해 Gradient가 전달되는 것을 계산했다.
- 해결:
  - Chain Rule에 따라 절댓값이 1보다 작은 Local Gradient가 반복해서 곱해지면 Gradient가 0에 가까워질 수 있다.
  - 초기 층의 파라미터 Gradient까지 작아지면 가중치 업데이트가 어려워진다.
  - Residual Connection은 Gradient를 직접 전달할 수 있는 경로를 추가하여 기울기 소실을 완화한다.
  - 기울기 소실과 기울기 폭발을 완전히 방지하는 것은 아니다.

#### 11. Shortcut이 존재하면 LayerNorm부터 Dropout까지 생략하는 것일까?

- 내가 세운 가설:
  - Shortcut 경로가 존재하기 때문에 기존 신경망 연산을 건너뛸 수 있다고 생각했다.
- 확인 과정:
  - shortcut = x 이후 LayerNorm, Attention, Dropout을 수행하는 코드 흐름을 확인했다.
  - 기존 입력값과 신경망 연산 결과를 더하는 과정을 비교했다.
- 해결:
  - Shortcut은 기존 연산을 생략하는 것이 아니라 기존 입력값을 직접 전달하는 별도의 경로다.
  - LayerNorm, Attention, Dropout은 정상적으로 수행된다.
  - 기존 표현에 새롭게 계산된 표현을 더한다.
  - 신경망 연산 결과가 0이더라도 기존 입력 표현은 그대로 전달된다.

#### 12. Transformer Block에서 return x가 필요한 이유

- 의문:
  - forward() 내부에서 연산을 모두 수행했는데 왜 x를 반환해야 할까?
- 해결:
  - 각 Transformer Block에서 가공한 토큰 표현은 다음 Transformer Block의 입력값으로 사용된다.
  - return x가 없다면 Python 함수는 None을 반환한다.
  - 연속된 Transformer Block의 연산이 이루어지려면 현재 Block의 연산 결과를 다음 Block에 전달해야 한다.

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| 교재 4.1 | GPT 전체 아키텍처 | Transformer Block의 구성 요소와 연결 순서 확인 |
| 교재 4.2 | LayerNorm의 정규화 및 학습 파라미터 | 평균·분산 손계산 및 LayerNorm 단위 테스트 4개 통과 |
| 교재 4.3 | GELU와 FeedForward의 역할 | Linear 파라미터 수 계산 및 FeedForward 단위 테스트 4개 통과 |
| 교재 4.4 | Shortcut Connection과 기울기 소실 | 일반 연결과 Residual Connection의 Gradient 손계산 비교 |
| 교재 4.5 | Transformer Block의 전체 구조 | LayerNorm, Attention, FFN, Dropout, Residual Connection의 실행 순서 확인 |
| AI | Local Gradient, dout, dx, dW의 관계 | 스칼라 연산의 Forward 및 Backward 손계산 |
| AI | nn.Parameter, nn.Linear, nn.Sequential | 모듈 초기화 및 forward() 구조 수정 |
| AI | LayerNorm의 파라미터 공유 | 입력 Shape와 파라미터 수 비교 |

### 코드 없이 답할 질문 3개

1. LayerNorm에서 평균을 빼고 표준편차로 나누는 이유는 각각 무엇이며, 정규화 이후 scale과 shift가 필요한 이유는 무엇인가?
2. Attention과 FeedForward는 토큰 표현을 가공하는 방식에서 어떤 차이가 있으며, FFN은 왜 Embedding Dimension을 확장했다가 다시 축소하는가?
3. Residual Connection에서 Shortcut 경로의 Local Gradient가 1인 이유는 무엇이며, 이 경로가 Forward와 Backward에서 각각 어떤 장점을 제공하는가?

## Day 7 - 2026-12-08

### 오늘 직접 구현한 것

- `GPTModel.forward()` — Token Embedding부터 Output Head까지 전체 Forward 연결
- `generate_text_simple()` — Greedy Decoding 기반 자기회귀 토큰 생성
- `calc_loss_batch()` — 하나의 Batch에 대한 Next-token Cross Entropy Loss 계산

### 오늘 확인한 shape와 수식

SMOKE_CONFIG 기준으로 실제 Selfcheck의 Shape Trace를 확인

| 연산 | Shape |
|---|---|
| Input IDs | `(2, 8)` |
| Token Embedding | `(2, 8, 64)` |
| Position Embedding | `(8, 64)` |
| Token + Position Embedding | `(2, 8, 64)` |
| Transformer Block 0 | `(2, 8, 64)` |
| Transformer Block 1 | `(2, 8, 64)` |
| Final LayerNorm | `(2, 8, 64)` |
| Output Head(Logits) | `(2, 8, 300)` |

- Flatten 이후 Logits: `(B × T, V)`
- Flatten 이후 Target: `(B × T,)`
- 개별 Loss 개수: `B × T`
- 평균 Loss Shape: `()` - 스칼라
- Cross Entropy Loss: `-ln(p_target)`의 평균
- 균등 확률을 가정한 초기 Loss: `ln(Vocab_Size)`
- Perplexity: `exp(Loss)`
- SGD 가중치 업데이트: `W_new = W_old - lr × gradient`

### 막힌 지점과 해결 과정

#### 1. 모든 토큰은 동일한 가중치를 사용하는 것일까?

**처음 생각과 궁금증**

- Q, K, V는 각각 독립적인 가중치를 사용한다고 배웠다. 그런데 여러 토큰의 Loss를 계산할 때는 동일한 가중치를 사용한다는 설명이 이해되지 않았다.
토큰의 개수가 증가하면 가중치의 개수도 증가하는 것인지 궁금했다.

**확인 및 해결**

입력 토큰 벡터와 가중치 행렬을 직접 그려보면서 생각했다. 각 Linear는 독립적인 가중치를 가지고 있지만 하나의 Linear 내부에서는 모든 토큰에 동일한 가중치 행렬을 적용한다.
입력과 출력의 Feature가 각각 2개라면 가중치는 4개다. 입력 토큰이 100개가 되더라도 가중치의 개수가 400개로 늘어나는 것은 아니다. 각 토큰의 예측 결과로부터 계산한 Loss는 공유된 가중치의 Gradient 계산에 기여한다.

**가중치의 개수는 토큰의 개수가 아니라 연산의 입력과 출력 차원에 의해 결정된다.**

#### 2. 왜 마지막 토큰 위치의 Logits만 사용하는 것일까?

**처음 생각과 궁금증**

GPTModel은 모든 토큰 위치에 대한 Logits를 반환하는데 왜 텍스트를 생성할 때는 마지막 위치의 Logits만 사용하는지 궁금했다.
또한 Context Size만큼 입력을 잘라낸다면 기존에 생성한 토큰들은 어떻게 되는지도 헷갈렸다.

**확인 및 해결**

각 토큰 위치의 Logits는 해당 토큰 자체가 아니라 다음 토큰에 대한 예측 점수다. 마지막 위치에서는 Causal Attention을 통해 현재 입력 범위의 모든 이전 토큰을 참조할 수 있다. 따라서 마지막 위치의 Logits를 이용해 다음 토큰을 선택한다.

- `idx`: 기존 입력과 지금까지 생성한 전체 토큰
- `idx_cond`: 현재 Forward에 사용할 최근 Context Size만큼의 토큰

#### 3. Flatten을 하는 이유와 Loss의 개수가 이해되지 않았다.

**처음 생각과 궁금증**

Logits의 Shape가 `(B, T, V)`일 때 Vocabulary Size까지 곱해야 전체 Loss의 개수가 된다고 생각했다. 또한 Target을 Flatten한 결과가 왜 `(6,)`인지, Cross Entropy의 반환값이 왜 Scalar인지도 헷갈렸다.

**확인 및 해결**

학생 2명이 각각 3개의 객관식 문제를 풀고 문제마다 선택지가 10개라고 생각해 보았다. 채점해야 하는 문제는 총 6개다. 선택지가 10개라고 해서 문제마다 Loss가 10개씩 발생하는 것은 아니다.

| 구분 | Shape |
|---|---|
| Logits | `(2, 3, 10)` |
| Flatten 이후 Logits | `(6, 10)` |
| Flatten 이후 Target | `(6,)` |
| 개별 Loss | `(6,)` |
| 평균 Loss | `()` |

Flatten은 Batch와 Token 축을 합쳐 예측 결과와 정답 토큰의 대응 관계를 유지하는 과정이다.

**예측 문제의 개수는 `B × T`이고 Vocabulary Size는 문제 하나당 선택지의 개수다.**

#### 4. 왜 학습 전 Loss는 ln(Vocab_Size) 근처일까?

**처음 생각과 궁금증**

Vocabulary Size가 커지면 Loss가 작아질 것이라고 반대로 생각했다.
Perplexity도 굳이 사용하는 이유가 이해되지 않았다. 개별 토큰의 예측 확률을 Softmax로 확인하는 것이 더 직관적이라고 생각했다.

**확인 및 해결**

모든 후보 토큰의 확률이 동일하다고 가정하면 정답 토큰의 확률은 `1/Vocab_Size`다.

Vocabulary Size가 커지면 정답 토큰의 확률은 낮아지고 Cross Entropy Loss는 커진다.

- Vocabulary Size 100 → 기준 Loss 약 4.605
- Vocabulary Size 1,000 → 기준 Loss 약 6.908

실제 초기 모델이 균등한 확률을 반환한다는 의미는 아니다. 구현 결과가 합리적인지 판단하기 위한 기준값이다. Perplexity는 새로운 정보를 추가하는 지표가 아니라 평균 Loss를 다른 척도로 표현한 값이다. 개별 예측 결과는 Softmax 확률로 확인하는 것이 더 직접적이고, 전체 예측 성능은 Loss나 Perplexity로 비교할 수 있다.

#### 5. Train Loss가 낮으면 좋은 모델이라고 할 수 있을까?

**처음 생각과 궁금증**

학습을 반복하여 Train Loss가 낮아졌다면 학습이 잘 이루어진 것이라고 생각했다.

**확인 및 해결**

학습 데이터의 정답을 외운 것인지, 학습한 패턴을 새로운 데이터에도 적용할 수 있는지는 Train Loss만으로 판단할 수 없다. Train Loss와 Validation Loss를 비교해야 하는 이유다.

- Overfitting: 학습 데이터에는 지나치게 맞춰졌지만 새로운 데이터에 일반화하지 못하는 상태
- Underfitting: 학습 데이터의 패턴조차 충분히 학습하지 못한 상태

또한 두 Loss의 간격이 작은 것보다 동일한 검증 조건에서 Validation Loss가 얼마나 낮은지가 모델 선택의 주요 기준이라는 것을 이해했다. Tiny-batch Overfit도 동일한 관점에서 생각할 수 있었다. 적은 데이터를 반복 학습시켜 Loss를 감소시키는 것은 학습 파이프라인에 대한 검증이지 일반화 능력에 대한 검증은 아니다.

#### 6. Gradient 초기화와 가중치 업데이트는 무엇이 다를까?

**처음 생각과 궁금증**

`optimizer.zero_grad()`를 호출하지 않으면 이전 Batch에서 업데이트한 가중치가 남아 있는 것이라고 생각했다. Learning Rate와 Gradient가 가중치 변화량에 어떤 영향을 주는지도 헷갈렸다.

**확인 및 해결**

가중치와 Gradient는 별개의 데이터다.

| 함수 | 역할 |
|---|---|
| `optimizer.zero_grad()` | 기존 Gradient 초기화 |
| `calc_loss_batch()` | Forward 및 Loss 계산 |
| `loss.backward()` | Gradient 계산 및 누적 |
| `optimizer.step()` | 실제 가중치 업데이트 |

이전 Gradient가 0.3이고 새로운 Gradient가 0.5라면 초기화하지 않았을 경우 0.8이 누적된다. SGD의 업데이트 수식을 통해 Learning Rate와 Gradient의 절댓값이 커질수록 가중치의 변화량도 커진다는 것을 이해했다. 가중치를 많이 변경하는 것이 학습의 목적은 아니다. Loss를 감소시키는 방향으로 적절하게 변경하는 것이 목적이다.

#### 7. model.eval()과 torch.no_grad()는 무엇이 다를까?

**처음 생각과 궁금증**

학습 모드와 Gradient 계산 여부를 하나의 개념으로 생각했다.

`model.train()` 상태라면 `torch.no_grad()` 내부에서 Loss를 계산해도 Backward가 가능할 것이라고 생각했다.

**확인 및 해결**

`model.train()`과 `model.eval()`은 Dropout 등의 동작 방식을 변경한다.

`torch.no_grad()`는 Autograd가 역전파에 필요한 연산 그래프를 기록하지 않도록 한다.

| 실행 상태 | Dropout | Backward |
|---|---|---|
| `model.train()` | 활성화 | 가능 |
| `model.eval()` | 비활성화 | 가능 |
| `train()` + `no_grad()` | 활성화 | 불가능 |
| `eval()` + `no_grad()` | 비활성화 | 불가능 |

일반적인 GPT Forward를 기준으로 정리했다. **모델의 동작 모드와 Gradient 추적 여부는 별개의 개념이다.**

#### 8. 학습한 가중치만 저장하면 이전 학습을 이어갈 수 있을까?

**처음 생각과 궁금증**

모델의 가중치만 저장하더라도 이전 학습 상태를 그대로 이어갈 수 있는지 궁금했다.

**확인 및 해결**

가중치만 복원해도 추가 학습은 가능하다. 하지만 AdamW가 관리하던 Gradient 이동평균 등의 최적화 상태는 새롭게 초기화된다.

추론만 수행한다면 Optimizer State는 필요하지 않다. 이전 최적화 상태를 유지하며 학습을 재개하려면 모델과 Optimizer의 상태 등을 함께 저장해야 한다.

### 참고 기록

| 항목 | 확인한 내용 | 검증 결과 |
|---|---|---|
| GPTModel | 전체 Forward Shape | 정상 |
| Greedy Generation | Context Size 범위 및 토큰 생성 | 통합 테스트 통과 |
| Cross Entropy | Logits와 Target의 Flatten | 통합 테스트 통과 |
| Causal Mask | 미래 토큰의 Score가 `-inf`, Softmax 이후 0 | 실제 Trace 확인 |
| Day 7 Selfcheck | `python tools/selfcheck.py --day 7 --trace` | 28 passed in 4.16s |
| SMOKE_CONFIG | 전체 파라미터 수 | 140,160개 |
| Train / Validation Loss | `calc_loss_loader()`의 동작 원리 | 개념 학습 완료 |
| 학습 루프 및 Checkpoint | 교재 5.2, 5.4 핵심 개념 | 개념 학습 완료 |

### 코드 없이 답할 질문 3개

1. Logits의 Shape가 `(B, T, V)`일 때 Flatten이 필요한 이유는 무엇이며, Vocabulary Size와 개별 Loss 개수는 어떤 관계가 있는가?
2. 여러 토큰이 동일한 가중치를 사용한다면 각 토큰의 Loss는 어떻게 해당 가중치의 학습에 기여하는가?
3. Tiny-batch Overfit을 통해 무엇을 검증할 수 있으며, 모델의 일반화 능력을 검증하기 위해서는 무엇이 추가적으로 필요한가?

## Day 8 - 2026-12-08

### 오늘 직접 구현한 것

- `prepare_for_classification()`
  - 사전 학습된 모델의 모든 파라미터 Freeze
  - 기존 Output Head를 감성 분류용 Linear로 교체
  - 마지막 Transformer Block과 Final LayerNorm Unfreeze
- `last_token_logits()`
  - Boolean Mask를 이용한 유효 토큰 구분
  - 리뷰별 마지막 non-pad 토큰 인덱스 계산
  - 모든 토큰이 Padding인 경우 인덱스 0을 사용하도록 예외 처리
  - Advanced Indexing을 이용한 리뷰별 분류 Logits 추출

### 오늘 확인한 shape와 수식

#### 1. 사전 학습과 감성 분류의 Output Head 비교

| 구분 | 사전 학습 | 감성 분류 |
|---|---|---|
| 입력 차원 | emb_dim | emb_dim |
| 출력 차원 | vocab_size | num_classes |
| 전체 Logits | (B, T, V) | (B, T, 2) |
| Loss 계산용 Logits | (B × T, V) | (B, 2) |
| Target | (B × T,) | (B,) |
| 개별 Loss 개수 | B × T | B |
| 평균 Loss | Scalar | Scalar |

사전 학습과 감성 분류 모두 Cross Entropy를 사용하지만 예측 대상과 정답의 개수가 다르다.

#### 2. 마지막 유효 토큰 인덱스 계산

```python
input_batch = [
    [12, 34, 56, 78, 0, 0],
    [21, 43, 65,  0, 0, 0],
    [ 0,  0,  0,  0, 0, 0]
]
```

| 연산 | 결과 | Shape |
|---|---|---|
| Boolean Mask | 유효 토큰 True, Padding False | (B, T) |
| `mask.sum(dim=1)` | [4, 3, 0] | (B,) |
| `length - 1` | [3, 2, -1] | (B,) |
| `clamp(min=0)` | [3, 2, 0] | (B,) |
| Advanced Indexing | 리뷰별 분류 Logits | (B, 2) |

### 막힌 지점과 해결 과정

#### 1. 문장 분류에서 왜 마지막 토큰을 사용하는가?

**처음 생각 및 궁금했던 점**

리뷰의 마지막 단어가 긍정이나 부정의 의미를 가지고 있지 않다면 감성 분류가 제대로 이루어지지 않는 것이 아닐까?

예를 들어 "시간이 너무 아깝다 이건"이라는 문장에서 마지막 단어인 "이건"만 가지고 부정적인 리뷰라는 것을 어떻게 판단하는지 궁금했다.

**확인 및 해결**

GPT는 Causal Attention을 사용한다. 현재 토큰의 문맥 표현을 계산할 때 자신과 이전 토큰을 참조할 수 있다.

따라서 마지막 토큰의 Logits를 사용한다는 것은 마지막 단어의 의미만 가지고 분류하는 것이 아니다. 이전 토큰들의 문맥 정보를 참조하여 만들어진 마지막 위치의 문맥 표현을 사용하는 것이다.

다만 문장 전체를 참조할 수 있다는 것이 모든 문맥 정보가 반드시 완벽하게 반영된다는 의미는 아니다.

#### 2. 왜 교재처럼 마지막 위치의 Logits를 사용하지 않는가?

**처음 생각 및 궁금했던 점**

교재에서는 `logits[:, -1, :]`를 사용하지만 과제에서는 마지막 non-pad 위치를 사용하도록 했다. 왜 굳이 마지막 유효 토큰의 위치를 계산해야 하는지 생각해 보았다.

**확인 및 해결**

리뷰 두 개를 예시로 들어보자.

"이 영화는 너무 재미있었다."

"뭔가 처음에는 서사가 그럴듯해서 몰입을 했는데 뒤로 갈수록 개연성이 떨어져서 별로였다."

이 두 리뷰는 길이가 다르다. 같은 길이의 Tensor로 만들기 위해 Padding을 추가하면 실제 마지막 토큰의 위치와 Tensor의 마지막 위치가 달라질 수 있다.

```python
A = [12, 34, 56, 0, 0]
B = [12, 34, 56, 0, 0, 0, 0]
```

A와 B는 실제로 동일한 토큰으로 구성된 문장이다. Padding의 개수만 다르다.

두 문장 모두 마지막 유효 토큰의 인덱스는 2이다. Causal Masking에 의해 인덱스 2에서는 이후 Padding을 참조할 수 없다.

따라서 동일한 모델의 평가 모드에서 마지막 유효 위치를 사용하면 뒤에 추가된 Padding의 영향을 받지 않는 분류 점수를 얻을 수 있다.

#### 3. 왜 모든 파라미터를 Freeze한 뒤 Output Head를 교체하는가?

**처음 생각 및 궁금했던 점**

모든 파라미터를 Freeze한 뒤 새로운 Output Head를 생성했는데 왜 새 Output Head는 별도로 Unfreeze하지 않는지 궁금했다.

**확인 및 해결**

`nn.Linear()`를 새롭게 생성하면 기존 Output Head와는 별개의 파라미터가 생성된다. 새로 생성된 파라미터는 기본적으로 `requires_grad=True`이다.

따라서 실행 순서에 따라 학습 가능한 파라미터가 달라진다.

| 실행 순서 | 기존 Backbone | 새로운 Head |
|---|---|---|
| Freeze → Head 교체 | False | True |
| Head 교체 → Freeze | False | False |

Head를 교체한 뒤 모든 파라미터를 Freeze한다면 새 Head까지 동결되므로 별도로 Unfreeze해야 한다.

또한 새로운 Head의 입력 차원을 가져오는 과정에서 `["emb_dim"]`을 사용하려고 했지만, 이는 정수가 아닌 문자열을 원소로 가지는 리스트였다.

기존 Output Head의 `in_features` 속성을 사용하여 모델 설정값을 별도로 전달받지 않고도 입력 차원을 가져올 수 있도록 구현했다.

```python
model.out_head = torch.nn.Linear(
    in_features=model.out_head.in_features,
    out_features=num_classes
)
```

#### 4. Transformer Block을 최소 하나 이상 Unfreeze해야 하는가?

**처음 생각 및 궁금했던 점**

감성 분류에 특화된 학습을 하기 위해서는 최소 한 개 이상의 Transformer Block을 반드시 Unfreeze해야 한다고 생각했다.

또한 Classification Head를 학습하면 Backbone에서 생성하는 문맥 표현도 변경될 것이라고 생각했다.

**확인 및 해결**

Transformer Block을 사용하는 것과 학습하는 것은 다르다.

모든 Transformer Block을 Freeze하더라도 Forward 연산은 정상적으로 수행된다. 다만 해당 파라미터에 대한 Gradient를 계산하지 않으므로 학습 과정에서 가중치가 변경되지 않는다.

| 구분 | Head-only | 마지막 Block Unfreeze |
|---|---|---|
| Backbone Forward | 수행 | 수행 |
| 문맥 표현 생성 방법 | 고정 | 일부 조정 가능 |
| 문맥 표현 분류 방법 | 학습 | 학습 |
| 학습 대상 파라미터 | 상대적으로 적음 | 상대적으로 많음 |
| Backward 연산 비용 | 상대적으로 낮음 | 상대적으로 높음 |

가장 이해하기 어려웠던 부분은 Head의 가중치를 변경해도 문맥 표현 자체는 변경되지 않는다는 것이었다.

서로 다른 두 리뷰에 대해 Backbone이 완전히 동일한 문맥 벡터를 반환한다고 가정해 보자.

```python
review_A = [0.2, 0.8]  # 긍정 리뷰의 문맥 벡터
review_B = [0.2, 0.8]  # 부정 리뷰의 문맥 벡터
```

Classification Head는 동일한 가중치와 편향을 사용하여 두 벡터를 연산한다.

따라서 Head의 가중치를 아무리 변경하더라도 동일한 문맥 벡터를 입력받으면 동일한 결과를 반환한다.

**Head-only는 문맥 정보를 해석하고 분류하는 방법을 학습하고, Transformer Block을 Unfreeze하면 문맥 정보를 만드는 방법까지 학습할 수 있다.**

그렇다고 반드시 Transformer Block을 Unfreeze해야 하는 것은 아니다. Head-only 방식으로 충분한 성능을 얻을 수 있다면 학습 범위를 넓힐 필요는 없다. 실제 검증 결과와 학습 비용을 비교하여 판단해야 한다.

#### 5. 개념은 이해했는데 왜 코드로 구현하기 어려웠을까?

**처음 생각 및 궁금했던 점**

마지막 유효 토큰을 사용해야 하는 이유는 이해했다. 하지만 실제 `last_token_logits()`를 구현하려고 하니 어디서부터 접근해야 할지 몰랐다.

Boolean Mask를 생성하고, 유효 토큰의 개수를 구하고, 각 리뷰에서 해당 위치의 Logits를 추출하는 과정을 코드로 연결하는 것이 어려웠다.

**확인 및 해결**

PyTorch 문법부터 생각하는 것이 아니라 내가 해결하고자 하는 문제를 작은 단위로 나누었다.

1. Padding이 아닌 토큰을 찾는다.
2. 리뷰별 유효 토큰의 개수를 구한다.
3. 개수에서 1을 빼 마지막 인덱스를 구한다.
4. 모든 토큰이 Padding이라면 인덱스를 0으로 변경한다.
5. 각 리뷰에서 해당 위치의 Logits를 가져온다.

```python
logits = model(input_batch)

mask = input_batch != pad_token_id
length = mask.sum(dim=1)
last = length - 1
last = last.clamp(min=0)

return logits[torch.arange(logits.shape[0]), last]
```

`sum(dim=1)`을 사용하는 이유는 토큰 축을 합산하여 리뷰마다 유효 토큰의 개수를 구하기 위해서다.

또한 Advanced Indexing을 사용할 때 리뷰 번호와 마지막 유효 토큰의 인덱스가 각각 대응된다는 것을 이해했다.

```python
batch_idx = [0, 1, 2]
last = [3, 2, 0]
```

위 두 인덱스를 사용하면 다음과 같은 위치의 Logits를 한 번에 추출할 수 있다.

```python
logits[0, 3, :]
logits[1, 2, :]
logits[2, 0, :]
```

개념을 이해하는 것과 문제 해결 과정을 설계하고 실제 코드로 표현하는 것은 다르다는 것을 느꼈다. 앞으로는 필요한 함수나 문법부터 찾기보다는 해결해야 할 문제와 연산 순서를 먼저 생각해야겠다.

#### 6. 모든 토큰이 Padding인 경우 왜 clamp를 사용하는가?

**처음 생각 및 궁금했던 점**

유효 토큰이 하나도 없다면 마지막 인덱스가 -1이 된다. 처음에는 음수 인덱스로 인해 오류가 발생할 것이라고 생각했다.

**확인 및 해결**

Python과 PyTorch의 일반적인 인덱싱에서 -1은 마지막 원소를 참조한다.

따라서 오류가 발생하는 것이 아니라 마지막 Padding 위치의 Logits를 가져오게 된다.

`clamp(min=0)`을 사용하는 이유는 인덱스 오류를 방지하기 위해서가 아니라, 모든 토큰이 Padding일 경우 첫 번째 위치를 사용한다는 과제의 요구사항을 충족하기 위해서다.

#### 7. 사전 학습 Loss와 감성 분류 Loss는 어떻게 다른가?

**처음 생각 및 궁금했던 점**

사전 학습 Loss는 문맥 정보를 생성하기 위한 것이고 감성 분류 Loss는 정답 클래스의 확률을 높이기 위한 것이라고 생각했다.

**확인 및 해결**

문맥 정보를 생성하는 것은 Backbone의 역할이다. Loss는 모델이 예측한 결과와 정답 사이의 차이를 측정하는 역할이다.

"나는 오늘 밥을 먹었다"라는 문장을 예시로 생각해 보았다.

| 참조 가능한 문맥 | 예측 대상 |
|---|---|
| 나는 | 오늘 |
| 나는 오늘 | 밥을 |
| 나는 오늘 밥을 | 먹었다 |

실제로는 각 문맥을 하나씩 입력하는 것이 아니라 Causal Masking을 통해 한 번의 Forward에서 각 위치의 다음 토큰을 동시에 예측한다.

Batch Size가 8이고 Context Length가 32라면 모든 위치가 학습 대상이라는 조건에서 256개의 개별 Loss를 계산한다.

반면 감성 분류에서는 리뷰 전체가 하나의 분류 대상이다. 마지막 유효 토큰의 Logits를 사용하기 때문에 8개의 개별 Loss를 계산한다.

**Cross Entropy의 계산 원리는 동일하지만 사전 학습은 토큰 단위의 예측이고 감성 분류는 리뷰 단위의 예측이다.**

#### 8. Validation Dataset과 Test Dataset을 구분하는 이유는 무엇인가?

**처음 생각 및 궁금했던 점**

Test Dataset은 가중치를 업데이트하는 데 사용하지 않는데 반복해서 테스트하면 왜 과적합의 문제가 발생할 수 있는지 궁금했다.

**확인 및 해결**

동일한 모델을 동일한 Test Dataset으로 반복 평가하는 것 자체는 과적합의 원인이 아니다.

문제는 Test 결과를 보고 학습률을 변경하거나 Unfreeze 범위를 조정하거나 여러 모델 중 하나를 선택하는 경우다.

직접적으로 가중치를 업데이트하지 않더라도 Test 결과가 모델 선택 과정에 반영되기 때문에 독립적인 최종 평가라는 목적을 잃게 된다.

Validation Dataset은 학습 과정에서 모델을 선택하고 학습 조건을 조정하기 위해 사용한다. Test Dataset은 최종적으로 선택한 모델의 일반화 성능을 평가하기 위해 사용한다.

#### 9. Notebook 실행 중 발생한 NameError

**발생한 오류**

```python
run_pytest('tests/test_finetune.py')
```

```text
NameError: name 'run_pytest' is not defined
```

**현재 확인한 내용**

현재 Jupyter Kernel에서 `run_pytest()`라는 이름이 정의되어 있지 않아 발생한 오류다.

노트북의 환경 설정 셀이나 보조 함수 정의 셀이 실행되지 않았을 가능성이 있다.

Fine-tuning 테스트 자체는 통과했으며, Notebook에서 발생한 오류는 별도의 실행 환경 문제로 구분했다.

실제 함수 정의 위치와 환경 설정 문제의 해결 여부는 아직 미확인이다.

### 참고 기록

| 참고 자료 | 참고 및 질문 내용 | 확인 결과 |
|---|---|---|
| 교재 6.1~6.7 | 분류 Fine-tuning의 구조와 학습 과정 | 사전 학습과 감성 분류의 차이 이해 |
| 교재 6.5 / 과제 명세 | Output Head 교체 및 일부 계층 Unfreeze | `prepare_for_classification()` 구현 |
| AI | Head-only Fine-tuning의 한계 | 문맥 표현 생성과 분류의 역할 구분 |
| AI | Boolean Mask, sum, clamp, Advanced Indexing | `last_token_logits()` 구현 |
| `tests/test_finetune.py` | 마지막 유효 위치 및 All-pad 예외 처리 | 개별 테스트 3개 통과, 전체 Fine-tuning 테스트 통과 |
| `tools/selfcheck.py --day 8` | Day 8 구현 검증 | 통과 |
| `gpt-lab.ipynb` | 실제 사전 학습 및 감성 분류 실행 | 실행 환경 오류 발생, 학습 결과 미확인 |

### 코드 없이 답할 질문 3개

**1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?**

GPT는 Causal Masking을 사용하기 때문에 마지막 유효 토큰 위치에서는 자신을 포함한 이전 토큰의 문맥 정보를 참조할 수 있다. 리뷰마다 길이가 다르므로 Tensor의 마지막 위치가 실제 마지막 토큰이라는 보장이 없다. 따라서 Padding이 아닌 마지막 유효 위치의 Logits를 사용하여 리뷰 전체의 감성을 분류한다.

**2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?**

사전 학습에서 얻은 문맥 표현 능력을 재사용하면서 감성 분류에 특화된 학습을 하기 위해서다. Classification Head는 생성된 문맥 정보를 분류하는 방법을 학습하고, 마지막 Transformer Block과 Final LayerNorm은 문맥 표현 자체를 분류에 적합하도록 조정한다. 나머지 층은 동결하여 기존 가중치를 유지하고 학습 비용을 줄인다.

**3. 사전 학습 Loss와 감성 분류 Loss의 목적은 어떻게 다른가?**

사전 학습에서는 각 토큰 위치에서 다음 토큰을 예측하고 정답 토큰과의 차이를 측정한다. 감성 분류에서는 마지막 유효 토큰 위치의 Logits를 사용하여 리뷰 전체의 정답 클래스와 예측 결과의 차이를 측정한다. 두 방식 모두 Cross Entropy를 사용하지만 사전 학습은 B × T개 위치를 대상으로 Loss를 계산하고 감성 분류는 B개의 리뷰를 대상으로 Loss를 계산한다.