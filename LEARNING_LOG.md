# 학습 로그

매일 종료 전에 짧게 기록합니다. 동료 코드나 AI의 구현 제안을 보기 전에는 내가 시도한 내용을 먼저 남기세요.

## Day N - YYYY-MM-DD

### 오늘 직접 구현한 것

-

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
- 손으로 확인한 계산:
- 반드시 성립해야 하는 조건:

### 막힌 지점과 해결 과정

- 증상:
- 내가 세운 가설:
- 시도 1:
- 시도 2:
- 해결 또는 다음 확인 항목:

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
|  |  |  |

### 코드 없이 답할 질문 3개

1.
2.
3.

## Day 2 - 2026-12-02

### 오늘 직접 구현한 것

- `get_pair_counts`: `Counter(zip(ids, ids[1:]))`로 인접한 두 token 쌍의 빈도를 셈
- `merge_pair`: `while`로 위치 `i`를 직접 옮기면서 왼쪽부터 겹치지 않게 `pair`를 `new_id`로 바꾼 새 리스트를 반환
- `BPETokenizer.train`: 쌍 빈도 계산 → (빈도, 작은 ID) 기준으로 쌍 선택 → 새 token을 `id_to_token`, `token_to_id`, `merges`에 등록 → 병합. 이걸 `vocab_size`까지 반복

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `ids`는 길이 n인 `list[int]`. `get_pair_counts`는 쌍 n-1개를 세서 `Counter`로 반환. `merge_pair`는 길이가 n - (치환 횟수)인 새 리스트를 반환
- 손으로 확인한 계산:
  - `merge_pair([5, 5, 5], (5, 5), 99)`: i=0에서 매칭 → `[99]`, 2칸 이동. i=2는 다음 원소가 없어서 그대로 적음 → `[99, 5]`
  - `'aaabdaaabac'`: `aa`(260) → `ab`(261) → `aaab`(262)를 합친 뒤 최대 빈도가 2 미만이 돼서 `vocab_size` 전에 멈춤
- 반드시 성립해야 하는 조건:
  - ID 범위: special 0~3, byte 4~259, merge token 260부터
  - `merge_pair`는 겹쳐서 치환하지 않고, 입력 리스트를 바꾸지 않음
  - 빈도가 같으면 ID가 작은 쌍을 고름 (`most_common()` 대신 docstring의 `key=` 규칙 사용)
  - encode → decode 하면 원문이 그대로 나옴
  - 직접 학습한 Smoke(300)·Light(1000) vocabulary가 제공된 파일과 `merges`, `id_to_token` 모두 일치

### 막힌 지점과 해결 과정

- 증상: `merge_pair` 테스트 4개 중 2개 실패. `[1, 2, 1, 2, 3]`이 `[99, 99, 3]`이 아니라 `[99, 2, 99, 2, 3]`으로 나오고, `[5, 5, 5]`에서는 `IndexError`
- 내가 세운 가설: 못 세움. 원인을 몰라서 AI에 디버깅을 요청함
- 시도 1: 루프에서 `i`를 찍어 보니(AI가 보여 줌) `for i in range(...)`는 반복마다 `i`를 새로 넣어서, 안에서 `i += 1`을 해도 2칸 건너뛰지 못함 → `while`로 바꾸고 `i`를 직접 1칸/2칸 옮기도록 고침
- 시도 2: 마지막 자리에서 `ids[i+1]`을 읽어서 범위를 벗어남. `[1, 2, 1, 2, 3]`은 마지막 `3`이 `pair[0]`과 달라서 `and` 앞 조건에서 멈춰 운 좋게 넘어갔던 것 → `if` 맨 앞에 `i + 1 < len(ids)`를 둠
- 해결 또는 다음 확인 항목: 두 군데를 고쳐서 Day 2 테스트 17개 통과. `while` 조건은 `i < len(ids)`로 두고, 다음 원소가 있는지는 `if`에서 따로 확인함 (`while i < len(ids) - 1`로 쓰면 마지막 원소가 빠짐)

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | BPE가 무엇을 하는지 개념 설명 | 제공된 Light vocabulary의 merge token을 decode해서 확인 |
| AI (Claude) | `get_pair_counts` 코드 검토 | `pytest tests/test_bpe.py`, 한글 byte 입력으로 확인 |
| AI (Claude) | `merge_pair`에 `get_pair_counts`가 필요한지(필요 없음), 겹치지 않게 바꾸는 방법 | `[5, 5, 5]`를 표로 따라감 |
| AI (Claude) | `merge_pair` 디버깅 (`for` 안의 `i += 1`, `IndexError`) | `while`과 `i + 1 < len(ids)`로 직접 고친 뒤 `TestMergePair` 통과 |
| AI (Claude) | `while` 종료 조건 (`i < len(ids)`와 `i + 1 < len(ids)`의 차이) | `i < len(ids) - 1`이면 `[5, 5, 5]`가 `[99]`가 돼서 마지막 원소가 빠지는 것 확인 |
| AI (Claude) | `train` 검토 | `selfcheck --day 2` 17개 통과, 직접 학습한 vocabulary가 제공 파일과 일치 |

구현 코드는 직접 작성함.

### 코드 없이 답할 질문 3개

1. byte token과 BPE merge token의 차이는 무엇인가?
   - byte token(4~259)은 byte 하나와 1:1로 대응해서 어떤 문자열이든 표현할 수 있다. merge token(260~)은 학습 중 자주 붙어 나온 두 token을 합친 것이라 여러 byte를 하나로 묶는다.
2. 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?
   - token마다 따로 글자로 바꾸지 않고, 모든 token의 byte를 먼저 이어 붙인 다음 한 번에 UTF-8로 decode하기 때문이다. 한 글자의 3 byte가 token 경계에서 갈라져도 이어 붙이면 다시 온전한 3 byte가 된다.
3. BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?
   - 인접한 쌍 중 가장 많이 나온 쌍을 고른다(빈도가 같으면 ID가 작은 쪽). 새 ID를 붙여 `id_to_token`, `token_to_id`에 등록하고 `merges`에 순서대로 추가한다. vocab이 `vocab_size`에 닿거나, 쌍이 없거나, 최대 빈도가 2 미만이면 멈춘다.

## Day 3 - 2026-12-02

### 오늘 직접 구현한 것

- `GPTDatasetV1.__init__`: `while`로 시작 위치 `i`를 0부터 `stride`씩 옮기면서, input은 `token_ids[i:i+max_length]`, target은 한 칸 뒤인 `token_ids[i+1:i+max_length+1]`로 잘라 `torch.tensor`로 바꿔 각 리스트에 추가

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `token_ids`는 길이 n인 `list[int]`. 샘플 하나는 input, target 모두 `(max_length,)` LongTensor. DataLoader 배치는 `(batch_size, max_length)` 두 개
- 손으로 확인한 계산:
  - token 33개, `max_length` 8, `stride` 8: 시작 0, 8, 16, 24 → 4개. 시작 24의 target은 25~32. 시작 32는 target에 40번이 필요해서 빠짐
  - token 10개, `max_length` 4: `stride` 2 → 시작 0, 2, 4 (3개), `stride` 4 → 0, 4 (2개), `stride` 6 → 0 (1개)
  - token 4개, `max_length` 4 → target을 채울 수 없어서 0개
  - Smoke BPE tokenizer로 만든 token 701개, `max_length` 32: `stride` 16 → 42개, `stride` 32 → 21개
- 반드시 성립해야 하는 조건:
  - `target[k] == input[k+1]` (한 칸 밀림)
  - 마지막 샘플도 target 끝인 `i + max_length` 위치의 token이 있어야 함 → 반복 조건 `i + max_length < len(token_ids)`
  - token이 `max_length`개 이하면 샘플이 0개
  - dtype은 `torch.long`

### 막힌 지점과 해결 과정

- 증상: TODO 주석만 보고는 무엇을 구현해야 하는지 감이 안 옴
- 내가 세운 가설: 따로 세우지 않고 AI에 무엇을 구현하는지 설명을 요청함
- 시도 1: 설명을 듣고 "시작 위치를 `stride`씩 옮기며 input과 한 칸 밀린 target을 잘라 tensor로 추가"로 정리. 반복을 어디까지 돌릴지는 33개 예시(시작 24는 되고 32는 안 됨)를 기준으로 `i + max_length < len(token_ids)`로 정함. Day 2 `merge_pair`처럼 `while`로 `i`를 직접 옮김
- 시도 2: 없음. 작성 후 Day 3 테스트 6개 통과
- 해결 또는 다음 확인 항목:
  - AI 검토에서 `i = int()`보다 `i = 0`이 읽기 쉽다는 의견을 받음 (동작은 같음)
  - `stride`가 0이면 `while`은 무한 루프, `range(..., stride)`는 바로 `ValueError`. 노트북은 `stride=ctx`라 지금은 문제없음

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 3에서 구현할 것 설명 (시작 위치·input·target 표, 반복 끝을 정하는 방법) | `pytest tests/test_dataset.py` 6개 통과 |
| AI (Claude) | 구현 검토 (종료 조건, 슬라이스, `stride` 0일 때 `while`과 `range` 차이) | 여러 (n, `max_length`, `stride`) 조합과 Smoke BPE tokenizer로 샘플 수를 손 계산과 비교 (AI가 실행해 보여 줌), `selfcheck --day 3` 통과 |

구현 코드는 직접 작성함.

### 코드 없이 답할 질문 3개

1. input과 target이 한 칸 차이인 이유는 무엇인가?
   - GPT는 지금까지 본 token으로 다음 token을 맞히는 모델이다. target을 한 칸 밀어 두면 input의 k번째 위치까지 본 상태에서 정답이 `target[k]`(= 다음 token)가 되어, 샘플 하나로 `max_length`개의 다음 token 예측 문제를 한 번에 만든다.
2. stride를 max_length보다 작게 하면 샘플 수와 겹침이 어떻게 달라지는가?
   - 시작 위치가 촘촘해져서 샘플 수가 늘고, 이웃한 샘플끼리 `max_length - stride`개 token이 겹친다. 같은 token을 여러 번 보게 되어 데이터는 늘지만 중복이 많아진다. `stride == max_length`면 겹침 없이 모든 token을 한 번씩 쓰고, `stride`가 더 크면 건너뛰는 token이 생긴다.
3. token embedding과 position embedding은 각각 무엇을 표현하는가?
   - token embedding은 "어떤 token인가"를 나타내는 벡터로, token ID마다 학습되는 `(vocab_size, emb_dim)` 표의 한 행이다. position embedding은 "문장에서 몇 번째 자리인가"를 나타내는 벡터로, 위치 0~`context_length - 1`마다 한 행이 있다. attention만으로는 순서를 모르기 때문에 두 벡터를 더해서, 같은 token이라도 위치가 다르면 다른 입력이 되게 한다.
