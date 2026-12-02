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
