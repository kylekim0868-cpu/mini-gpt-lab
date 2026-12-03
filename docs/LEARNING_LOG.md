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