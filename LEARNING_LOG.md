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

## Day 4 - 2026-12-02

### 오늘 직접 구현한 것

- `scaled_dot_product_attention`: `queries`와 `transpose(-1, -2)`로 마지막 두 축을 바꾼 `keys`를 곱해 score를 만들고, mask가 있으면 True 칸을 `masked_fill`로 `-inf`로 채움. `sqrt(D)`로 나눈 뒤 마지막 축으로 softmax해서 `attn_weights`를 구하고, `values`와 곱해 `context_vec`을 만듦. dropout이 있으면 dropout을 거친 weight로 가중합하고, 반환하는 `attn_weights`는 dropout 전 값

### 오늘 확인한 shape와 수식

- 입력/출력 shape: `queries`, `keys`, `values`는 W_query, W_key, W_value를 거친 `(B, T, D)` (Day 5에서는 `(B, H, T, D)`). score와 `attn_weights`는 `(..., T, T)`, `context_vec`은 `(..., T, D)`. mask는 `(T, T)` bool이고 앞쪽 축으로 broadcast됨
- 손으로 확인한 계산:
  - `x = [[1, 0], [0, 1], [1, 1]]`을 q, k, v에 모두 넣으면 score는 `[[1, 0, 1], [0, 1, 1], [1, 1, 2]] / √2`
  - 0번 행: `softmax([1, 0, 1] / √2)` = `[0.4011, 0.1978, 0.4011]`로 함수 결과와 같음
  - causal mask (T=4): 행 i = query i, 열 j = key j. j > i인 칸만 True
- 반드시 성립해야 하는 조건:
  - `attn_weights`의 각 행 합 = 1 (softmax는 마지막 축)
  - mask가 True인 미래 칸의 weight = 0, 첫 token은 자기 자신에게 weight 1
  - 뒤쪽 token을 바꿔도 앞쪽 출력은 그대로 (정보 누출 없음)
  - 4차원 입력은 head별로 따로 계산한 결과와 같음 → transpose는 음수 축으로 마지막 두 축만
  - 반환하는 weight는 dropout 전 값
  - mask로 `-inf`를 먼저 채우고 나중에 `√D`로 나눠도 `-inf ÷ 양수 = -inf`라 결과가 같음

### 막힌 지점과 해결 과정

- 증상: `pytest tests/test_attention_practice.py`가 테스트를 모으기 전에 `ModuleNotFoundError: No module named 'torch'`로 멈춤. 프롬프트에는 `(gpt-lab)`이 떠 있었음
- 내가 세운 가설: 따로 세우지 않고 AI에 출력을 보여 줌
- 시도 1: 출력 첫 줄이 `Python 3.14.7`, `/Library/Frameworks/Python.framework/...`였음 → gpt-lab 환경이 아니라 시스템 Python의 pytest가 PATH에서 먼저 잡힌 것. `python -m pytest`로 실행하니 gpt-lab 환경의 pytest로 돌아가서 10개 통과
- 시도 2: 없음
- 해결 또는 다음 확인 항목:
  - 앞으로 테스트는 `python -m pytest ...`로 실행. 이상하면 `which -a python pytest`로 첫 줄이 gpt-lab 환경인지 확인
  - AI 검토에서 첫 줄에 같은 matmul이 조건 표현식 양쪽에 두 번 들어가 길다는 의견을 받음. score를 먼저 계산하고 `if`로 mask를 적용하면 읽기 쉬움 (동작은 같아서 그대로 커밋)
  - Day 5의 `self.mask`는 0/1 float라서 `masked_fill`에 넘기기 전에 bool로 바꿔야 함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 4에서 구현할 것 설명 (4단계, 입출력 shape, 자주 하는 실수, PyTorch API 이름) | `pytest tests/test_attention_practice.py` 10개 통과 |
| AI (Claude) | q, k, v가 W를 거친 값인지, mask가 True/False bool인지 | docstring과 테스트의 `causal()`(`dtype=torch.bool`, `diagonal=1`)로 확인 |
| AI (Claude) | pytest `ModuleNotFoundError: torch` 원인 (시스템 Python의 pytest가 실행됨) | `python -m pytest`로 gpt-lab 환경에서 실행해 통과 |
| AI (Claude) | 구현 검토 (축, mask와 나누기 순서, dropout, 가독성) | 0번 행 손 계산, `F.scaled_dot_product_attention`과 4D causal 비교, dropout p=0.5, MPS 결과 비교 (AI가 실행해 보여 줌), `selfcheck --day 4` 통과 |

구현 코드는 직접 작성함.

### 코드 없이 답할 질문 3개

1. attention score의 (i, j)는 무엇을 뜻하는가?
   - i번째 token의 query와 j번째 token의 key를 내적한 값이다. i번째 token이 j번째 token을 얼마나 참고할지 나타내는 정규화 전 점수로, 클수록 softmax 뒤 weight가 커져서 i번째 출력에 j번째 value가 많이 섞인다.
2. score를 sqrt(head_dim)으로 나누는 이유는 무엇인가?
   - 내적은 D개 곱의 합이라 D가 클수록 값의 크기가 커진다 (성분이 평균 0, 분산 1이면 분산이 약 D). 그대로 softmax하면 한 칸에 weight가 거의 1로 몰리고 나머지는 0에 가까워져서 gradient가 아주 작아지고 학습이 잘 안 된다. `√D`로 나누면 분산이 1 근처로 유지된다.
3. causal mask의 대각선을 가리면 안 되는 이유는 무엇인가?
   - 대각선(i, i)은 미래가 아니라 현재 token 자신이다. i번째 위치는 0~i번째 token을 볼 수 있어야 한다. 대각선까지 가리면 첫 token(0번 행)은 볼 수 있는 칸이 하나도 없어서 행 전체가 `-inf`가 되고, softmax가 0/0이 되어 nan이 나온다 (대각선까지 가린 mask로 돌리면 0번 행이 전부 nan인 것 확인).

## Day 5 - 2026-12-03

### 오늘 직접 구현한 것

- `MultiHeadAttention.forward`: x를 W_query, W_key, W_value에 통과시킨 뒤 `view`로 `(B, T, H, D)`로 나누고 `transpose(1, 2)`로 head 축을 앞으로 보냄. `causal_mask`가 True면 `self.mask.bool()[:T, :T]`, 아니면 `None`을 mask로 씀. Day 4 `scaled_dot_product_attention`을 `self.dropout`과 함께 한 번 호출하고, `transpose(1, 2)` → `contiguous()` → `view`로 head를 다시 합친 뒤 `out_proj`를 통과시킴. `return_attention_weights`면 weight도 같이 반환

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - x `(B, T, d_in)` → W_query, W_key, W_value `(B, T, d_out)` → view `(B, T, H, D)` → transpose `(B, H, T, D)`
  - mask: `self.mask`는 `(context_length, context_length)` 0/1 float → `.bool()`로 True/False, `[:T, :T]`로 `(T, T)`. score `(B, H, T, T)`에 broadcast됨
  - attention 결과: `context_vec` `(B, H, T, D)`, `attn_weights` `(B, H, T, T)`
  - 결합: transpose `(B, T, H, D)` → contiguous → view `(B, T, d_out)` → out_proj `(B, T, d_out)`
- 손으로 확인한 계산: token 3개 `a=[0,1,2,3]`, `b=[10,11,12,13]`, `c=[20,21,22,23]`, d_out=4, H=2, D=2
  - 맞는 방법 (view `(B, T, H, D)` → transpose): head 0 = `[[0,1], [10,11], [20,21]]`, head 1 = `[[2,3], [12,13], [22,23]]`. 각 head가 모든 token의 같은 feature 구간을 가짐
  - 바로 view `(B, H, T, D)`: head 0 = `[[0,1], [2,3], [10,11]]`. shape는 맞지만 a의 뒷부분이 "token 1"로, b의 앞부분이 "token 2"로 들어가서 token과 head가 섞임
- 반드시 성립해야 하는 조건:
  - 출력 `(B, T, d_out)`, weight `(B, H, T, T)`. d_in과 d_out이 달라도 됨
  - weight 각 행 합 = 1, 미래 칸 weight = 0, 대각선은 가리지 않음
  - 뒤쪽 token을 바꿔도 앞쪽 출력은 그대로. `causal_mask=False`면 미래도 봄
  - Day 4 함수 한 번 호출 결과 = head마다 feature 구간을 잘라 for문으로 따로 계산한 결과
  - 같은 가중치를 넣은 `nn.MultiheadAttention`과 출력, head별 weight가 같음
  - dropout은 train 모드에서만 적용되고 eval 모드에서는 결과가 고정됨
  - `self.mask`는 buffer라서 모델을 `.to("mps")`로 옮기면 같이 옮겨짐

### 막힌 지점과 해결 과정

- 증상: head 분리 3줄은 먼저 썼는데, mask 단계에서 막힘. docstring에는 "`self.mask`를 bool로 바꿔 `[:T, :T]`만 사용"이라고 돼 있는데 `forward` 인자에는 `causal_mask`만 있어서 `self.mask`가 어디 있는지, 둘이 무슨 관계인지, bool로 어떻게 바꾸는지 몰랐음
- 내가 세운 가설: 따로 세우지 않고 AI에 질문함
- 시도 1: `__init__`의 `self.register_buffer("mask", torch.triu(...))`가 `self.mask`를 만든다는 것을 확인. `causal_mask`는 mask를 쓸지 말지 정하는 True/False 스위치이고, `self.mask`가 실제로 가릴 칸이 적힌 텐서. 작은 `triu` 텐서에 `.bool()`과 `[:2, :2]`를 해 보고 결과를 확인한 뒤 구현해서 12개 통과
- 시도 2: 없음
- 해결 또는 다음 확인 항목:
  - 결합할 때 matmul로 새로 나온 `(B, H, T, D)`를 transpose하면 메모리가 연속이 아니라서 바로 view하면 RuntimeError가 남. docstring의 "자주 하는 실수"를 보고 처음부터 `contiguous()`를 넣음 (에러가 나는 것과 `contiguous()` 뒤에는 되는 것을 AI가 작은 텐서로 실행해 보여 줌)
  - AI 검토에서 `x.shape[0]`, `x.shape[1]`이 다섯 번 반복되니 맨 위에서 `B, T, _ = x.shape`로 받고, `querys`를 Day 4 함수 인자 이름인 `queries`로 바꾸면 읽기 쉽다는 의견을 받음 (동작은 같아서 그대로 커밋)

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 5에서 구현할 것 설명 (6단계 shape 표, head 분리 원리, mask 준비, 한 번 호출로 되는 이유, contiguous) | `python -m pytest tests/test_attention.py` 12개 통과 |
| AI (Claude) | `self.mask`가 생기는 위치(`register_buffer`), `causal_mask`와의 차이, `.bool()`과 `[:T, :T]` 사용법 | `src/attention.py`의 `__init__` 확인, 작은 `triu` 텐서로 `.bool()`과 슬라이싱 결과 확인 (AI가 실행해 보여 줌) |
| AI (Claude) | 구현 검토 (가독성) | `nn.MultiheadAttention` 비교, head별 for문 비교, T=context_length와 T=1, dropout 0.5 eval/train, MPS 결과 비교 (AI가 실행해 보여 줌), `selfcheck --day 5` 통과 |

구현 코드는 직접 작성함.

### 코드 없이 답할 질문 3개

1. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는 무엇인가?
   - Day 4 함수는 matmul, mask, softmax를 마지막 두 축에만 적용하고 앞의 축은 batch처럼 다룬다. 그래서 `(B, H, T, D)`를 넣으면 B×H개의 `(T, D)` attention을 서로 섞지 않고 한 번에 계산한다. head마다 for문으로 따로 계산한 결과와 같은 것을 확인했다. for문보다 큰 행렬곱 한 번이 GPU에서 빠르다.
2. multi-head attention은 Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?
   - head 하나면 token마다 softmax 한 번으로 볼 곳을 정해야 해서 한 가지 관계밖에 담지 못한다. d_out을 H개 구간으로 나누면 각 head가 다른 부분공간에서 따로 attention해서 서로 다른 관계를 동시에 볼 수 있다. H×D = d_out이라 계산량은 head 하나일 때와 비슷하다. 합친 뒤 out_proj로 head들의 결과를 섞는다.
3. transpose 후 view 전에 contiguous()가 필요한 이유는 무엇인가?
   - view는 데이터를 복사하지 않고 같은 메모리를 다른 shape으로 읽는다. 그래서 원소가 새 shape 순서대로 메모리에 놓여 있어야 한다. transpose는 데이터를 옮기지 않고 축을 읽는 순서(stride)만 바꾸기 때문에 결과가 메모리상 연속이 아니고, 그대로 view하면 RuntimeError가 난다. contiguous()가 새 순서대로 복사해 연속 메모리로 만들어 준다. (reshape는 필요하면 알아서 복사한다.)

## Day 6 - 2026-12-03

### 오늘 직접 구현한 것

- `LayerNorm.forward`: 마지막 축(`dim=-1`, `keepdim=True`)으로 평균과 분산(`unbiased=False`)을 구하고 `scale * (x - mean) / sqrt(var + eps) + shift`를 반환
- `FeedForward.__init__`: `self.layers`를 `nn.Sequential(Linear(C, 4C), GELU(), Linear(4C, C))`로 정의
- `TransformerBlock.forward`: pre-LN + shortcut. `norm1 → att → drop_shortcut`의 결과를 x에 더하고, 그 x로 `norm2 → ff → drop_shortcut`의 결과를 다시 더함

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - LayerNorm: x `(B, T, C)` → mean, var `(B, T, 1)` → 출력 `(B, T, C)`. scale, shift `(C,)`는 마지막 축으로 broadcast됨
  - FeedForward: `(B, T, C)` → Linear `(B, T, 4C)` → GELU `(B, T, 4C)` → Linear `(B, T, C)`. Linear는 마지막 축만 바꾸고 `(B, T)`는 batch처럼 그대로 둠
  - TransformerBlock: 입력과 출력 모두 `(B, T, C)`. 두 경로의 결과도 `(B, T, C)`라서 x에 그대로 더할 수 있음
- 손으로 확인한 계산: LayerNorm(C=4), scale=1, shift=0
  - `[1, 2, 3, 6]`: mean 3, 평균과의 차이 `[-2, -1, 0, 3]`, 제곱 합 14, var = 14/4 = 3.5, std ≈ 1.87 → 출력 ≈ `[-1.07, -0.53, 0, 1.60]`
  - `[10, 20, 30, 40]`: mean 25, var 125 → 출력 ≈ `[-1.34, -0.45, 0.45, 1.34]`. 원래 크기가 10배 달라도 둘 다 평균 0, 표준편차 1로 들어옴
  - `unbiased=True`(n-1로 나눔)면 var가 4.67, 166.7이 됨. 무작위 입력에서 `nn.LayerNorm`과 최대 0.048 차이가 남 (`unbiased=False`는 2.4e-7)
  - FFN 파라미터 수: C=32일 때 32×128+128 + 128×32+32 = 8,352. C=768(GPT-2 small)이면 4,722,432
- 반드시 성립해야 하는 조건:
  - LayerNorm 출력은 token마다 평균 0, 표준편차 1이고 `nn.LayerNorm`과 같음. 다른 샘플의 크기와 상관없이 token마다 따로 정규화됨
  - mean에서 `keepdim`을 빼면 `(B, T)`가 되어 보통은 RuntimeError가 남. 다만 B=1이고 T==C면 에러 없이 틀린 축으로 빼짐
  - FFN은 비선형이고(GELU가 없으면 Linear 하나와 같음), token 사이를 섞지 않음
  - block의 att.out_proj와 ff 마지막 Linear를 0으로 만들면 출력 = 입력. post-LN(더한 뒤 norm)이면 이 조건이 깨짐
  - block 안에서도 causal: 뒤쪽 token을 바꿔도 앞쪽 출력은 그대로
  - gradient가 att와 ff 양쪽 파라미터에 흐름
  - `drop_shortcut`은 forward 한 번에 2번 호출됨. train 모드(drop_rate=0.5)에서는 두 번 결과가 다르고 eval 모드에서는 같음
  - MPS 결과가 CPU와 같음 (최대 차이 4.8e-7)

### 막힌 지점과 해결 과정

- 증상: TransformerBlock 첫 구현에서 `drop_shortcut`을 빼먹었는데 Day 6 테스트 13개가 모두 통과함
- 내가 세운 가설: 테스트가 다 통과해서 문제가 있는 줄 몰랐음
- 시도 1: AI 검토에서 `drop_shortcut`에 forward hook을 달고 train 모드, drop_rate=0.5로 돌려 봄 → 호출 횟수 0. 테스트는 대부분 drop_rate=0이라 dropout이 있든 없든 결과가 같고, drop_rate=0.5인 테스트 하나는 `eval()` 모드라서 dropout이 꺼져 있어서 못 잡은 것
- 시도 2: att 결과와 ff 결과 각각에 더하기 전에 `self.drop_shortcut`을 넣음 → 호출 횟수 2, train 모드에서는 두 번 결과가 다르고 eval 모드에서는 같음. 13개 통과
- 해결 또는 다음 확인 항목:
  - 테스트가 통과해도 docstring의 순서(`norm → att → drop_shortcut → 더하기`)를 한 단계씩 대조해 봐야 함
  - FeedForward는 `self.layers`를 정의한 뒤 원래 있던 `raise NotImplementedError` 줄을 지우지 않아서 4개가 NotImplementedError로 실패함. AI가 찾아서 그 줄과 공백 줄을 지움
  - LayerNorm은 mean과 var가 무엇인지부터 몰라서 AI에 물어봄. `[1, 2, 3, 6]` 예시로 평균, 분산, n과 n-1의 차이, `keepdim`이 필요한 이유를 확인한 뒤 구현함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 6에서 구현할 것 설명 (TODO 3개, shape, `keepdim`, `unbiased=False`, pre-LN 구조, 자주 하는 실수) | `python -m pytest tests/test_model.py -k "LayerNorm or FeedForward or TransformerBlock"` 13개 통과 |
| AI (Claude) | mean과 var의 뜻, `Tensor.mean`과 `Tensor.var`의 `dim`, `keepdim`, `unbiased` 인자 | LayerNorm 테스트 4개 통과, `[1, 2, 3, 6]` 손계산과 출력 비교, `nn.LayerNorm`과 비교 (AI가 실행해 보여 줌) |
| AI (Claude) | FFN이 Linear 2개 + GELU인 이유, `nn.Linear`의 shape 읽는 법 | FeedForward 테스트 4개 통과, 층마다 shape 출력 (AI가 실행해 보여 줌) |
| AI (Claude) | TransformerBlock 검토 | `drop_shortcut` 누락 발견 (hook으로 호출 횟수 확인), 고친 뒤 train/eval 비교, sublayer 0 → 출력 = 입력, causal, MPS 비교 (AI가 실행해 보여 줌), `selfcheck --day 6` 통과 |

구현 코드는 직접 작성함. FeedForward에 남아 있던 `raise NotImplementedError` 줄만 AI가 지움.

### 코드 없이 답할 질문 3개

1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는 무엇인가?
   - token 하나의 C개 feature(마지막 축)를 묶는다. token마다 자기 값만으로 정규화하니까 batch 크기나 다른 샘플, 다른 token의 영향을 받지 않는다. 그래서 생성할 때 B=1이어도 학습 때와 똑같이 동작하고, 미래 token의 정보가 통계를 통해 섞여 들어오지도 않는다. 층을 깊게 쌓아도 값의 크기가 일정하게 유지돼서 학습이 안정된다.
2. attention과 FeedForward 중 token 사이 정보를 섞는 모듈은 무엇인가?
   - attention이다. attention은 weight `(T, T)`로 여러 token의 value를 가중합한다. FeedForward의 Linear는 마지막 축(C)만 바꾸고 `(B, T)`는 batch처럼 다뤄서 token마다 같은 가중치로 따로 계산한다. 한 token을 바꿔도 다른 token의 FFN 출력은 그대로다.
3. shortcut(residual) 연결에서 입력과 변환 결과가 같은 표현 크기를 가져야 하는 이유는 무엇인가?
   - shortcut은 `x + f(x)`처럼 원소끼리 더하는 것이라 두 텐서의 shape이 같아야 한다. 그래서 attention은 d_out = emb_dim으로 만들고, FFN은 4C로 넓혔다가 다시 C로 줄인다. 크기가 같으니 sublayer 출력이 0이면 block이 입력을 그대로 내보내고, gradient도 덧셈을 통해 앞 층까지 바로 전달된다.

## Day 7 - 2026-12-07

### 오늘 직접 구현한 것

- `GPTModel.forward`: `tok_emb(in_idx)`에 `pos_emb(arange(T, device=in_idx.device))`를 더하고 `drop_emb → trf_blocks → final_norm → out_head`를 거쳐 logits를 반환
- `calc_loss_batch`: `model(input_batch)`의 logits `(B, T, V)`와 target `(B, T)`를 `flatten(0, 1)`로 펴서 `F.cross_entropy`에 넣음
- `generate_text_simple`: `max_new_tokens`번 반복. 뒤쪽 `context_size`개만 모델에 넣고, 마지막 위치 logits에서 `argmax(dim=-1, keepdim=True)`로 고른 token을 `idx` 뒤에 `cat(dim=1)`로 붙임. 함수 전체를 `@torch.no_grad()`로 감쌈
- 노트북 Day 7 셀 실행: 초기 loss, tiny-batch overfit, Smoke 학습, greedy 생성

### 오늘 확인한 shape와 수식

- 입력/출력 shape (Smoke config, B=2, T=8, C=64, V=300):
  - GPTModel: in_idx `(2, 8)` → tok_emb `(2, 8, 64)` + pos_emb `(8, 64)` → `(2, 8, 64)` (pos_emb가 batch마다 broadcast됨) → trf_blocks 2개 `(2, 8, 64)` → final_norm `(2, 8, 64)` → out_head `(2, 8, 300)`. 파라미터 140,160개
  - calc_loss_batch: logits `(B, T, V)` → `(B*T, V)`, target `(B, T)` → `(B*T,)` → loss는 스칼라 `()`
  - generate_text_simple: `(B, T)` → 반복마다 모델 입력 `(B, ≤context_size)` → 마지막 위치 `(B, V)` → argmax `(B, 1)` → 이어 붙여 `(B, T+1)`. 끝나면 `(B, T + max_new_tokens)`
- 손으로 확인한 계산:
  - 학습 전 loss ≈ ln(V): ln(300) = 5.704, 노트북 초기 loss 5.939. 테스트 config는 V=200이라 ln(200) ≈ 5.3
  - 위치마다 `-log softmax(logits)[정답]`을 구해 평균 낸 값과 `calc_loss_batch` 결과의 차이가 0
  - 펴는 순서: `(2, 3, 4)` 장난감 tensor를 `flatten(0, 1)` 하면 행이 b0 위치0, b0 위치1, b0 위치2, b1 위치0 … 순서가 됨. target도 같은 순서로 펴져서 logits 행 i와 정답 i가 짝이 맞음. target을 transpose해서 펴면 loss가 5.888로 에러 없이 틀린 값이 나옴
  - context window: prompt 30개에 20개를 생성하면 `(1, 50)`. 모델에 들어간 길이는 `[30, 31, 32, 32, 32]`로 32에서 잘림
- 반드시 성립해야 하는 조건:
  - 같은 token 8개를 넣어도 위치마다 출력이 다름 (pos_emb가 더해짐)
  - 마지막 token을 바꿔도 앞 7개 위치의 logits는 그대로 (모델 전체가 causal)
  - 모든 파라미터에 gradient가 흐름
  - loss는 float32 스칼라이고 grad가 연결돼 있음
  - generate는 prompt를 그대로 두고 뒤에만 붙임. 한 step씩 손으로 돌린 결과와 같음. 출력은 `requires_grad=False`이고 함수가 끝나면 grad 모드가 돌아옴
  - T가 context_length(32)를 넘으면 pos_emb에서 IndexError가 남. generate가 뒤쪽 `context_size`개만 자르는 이유
  - MPS 결과가 CPU와 같음 (forward 최대 차이 4.8e-7, loss 차이 0, generate 결과 동일)

### Smoke 실행 결과 (노트북)

- 데이터: train 270개 sample (67 steps/epoch), val 55개 sample, 1 epoch, 로컬 Mac MPS
- 초기 loss 5.939 (ln(300) = 5.704), tiny-batch overfit 5.850 → 0.0030 (200 step)
- 학습 loss:

  | step | train loss | val loss |
  | ---: | ---: | ---: |
  | 0 | 5.750 | 5.802 |
  | 20 | 4.825 | 4.879 |
  | 40 | 4.483 | 4.498 |
  | 60 | 4.556 | 4.434 |

  step 60에서 train loss가 조금 올랐지만 평가 batch에 따른 흔들림이고 val loss는 계속 내려감
- greedy 생성: "이 영화는"(4 token) → 44 token. 출력 대부분이 `�`
  - 한글 한 글자는 UTF-8로 3바이트인데 vocab 300은 대부분 1바이트 token임. 덜 학습된 모델이 바이트를 올바른 순서로 잇지 못하면 `decode`가 `errors="replace"`로 `�`를 넣음. Smoke 규모에서는 정상

### 막힌 지점과 해결 과정

- 증상: `GPTModel.forward` 첫 구현에서 테스트 4개가 모두 실패. 3개는 `IndexError: index out of range in self`, `test_position_matters`는 "위치 0과 1의 출력이 같습니다" AssertionError
- 내가 세운 가설: pos_emb에도 tok_emb처럼 `in_idx`를 넣으면 된다고 봄
- 시도 1: `self.pos_emb(in_idx)` → token ID(0~199)를 위치 번호로 써서, 행이 context_length(32)개뿐인 pos_emb에서 IndexError. `[[7, 7]]` 입력은 범위 안이라 에러는 안 났지만 두 위치 모두 7번 행을 받아 출력이 같아짐
- 시도 2: `self.pos_emb(torch.arange(T))` → CPU 테스트 4개 통과. 그런데 MPS에 올린 모델에서는 `RuntimeError: Passed CPU tensor to MPS op`. `arange`는 device를 안 주면 CPU에 만들어지고, 테스트는 CPU에서만 돌아서 못 잡음
- 시도 3: `torch.arange(T, device=in_idx.device)` → MPS에서도 동작, CPU와 최대 차이 4.8e-7
- 해결 또는 다음 확인 항목:
  - 위치 번호(0..T-1)와 token ID는 다른 값임. pos_emb에는 위치 번호를 넣어야 함
  - CPU 테스트가 통과해도 MPS에서 한 번 돌려 봐야 함. 새 tensor를 만들 때는 device를 입력에 맞춤
  - `calc_loss_batch`는 `(B, T, V)`를 `(N, C)`로 펴는 방법을 몰라서 AI에 물어봄. 장난감 tensor로 `flatten`, `view`, `reshape`의 결과와 펴는 순서를 확인한 뒤 구현함
  - `generate_text_simple`은 무엇을 해야 하는지 물어봄. 음수 슬라이싱, `argmax`의 `keepdim`, `cat`의 shape를 장난감 tensor로 확인한 뒤 구현함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 7에서 구현할 것 설명 (TODO 3개, shape 흐름, 위치 인덱스와 device, cross entropy 입력 모양, context 자르기, 자주 하는 실수) | Day 7 테스트 28개 통과, `selfcheck --day 7 --trace` 통과 |
| AI (Claude) | `GPTModel.forward` 검토 2번 (pos_emb에 token ID를 넣은 것, `arange`의 device) | GPTModel 테스트 4개 통과, 같은 token 8개의 위치별 출력, causal, MPS 비교 (AI가 실행해 보여 줌) |
| AI (Claude) | `(B, T, V)`를 `(N, C)`로 펴는 법: `flatten(0, 1)`, `view`, `reshape`의 차이와 펴는 순서 | 장난감 tensor 출력, loss 테스트 3개와 overfit 테스트 통과, 손계산과 비교, MPS 비교 (AI가 실행해 보여 줌) |
| AI (Claude) | `generate_text_simple`의 단계: 음수 슬라이싱, `[:, -1, :]`, `argmax(keepdim=True)`, `cat(dim=1)`, `no_grad` | 장난감 tensor shape, generate 테스트 4개 통과, 한 step씩 손으로 돌린 결과와 비교, context를 넘겨 생성, MPS 비교 (AI가 실행해 보여 줌) |
| AI (Claude) | 노트북 Smoke 결과 해석 (생성 결과가 `�`인 이유) | `bpe.decode`의 `errors="replace"` 확인 |

구현 코드는 모두 직접 작성함.

### 코드 없이 답할 질문 4개

1. final_norm 출력과 out_head의 logits는 각각 무엇을 표현하는가?
   - final_norm 출력 `(B, T, C)`는 위치마다 그 token과 앞쪽 문맥을 모두 반영한 C차원 표현을 정규화한 것이다. 아직 vocabulary와 상관없는 hidden state다. out_head는 이 벡터를 V개 token 각각의 점수로 바꾼다. 그래서 logits `(B, T, V)`의 위치 t 값은 "t 다음에 올 token이 vocabulary의 각 token일 점수"다. softmax 전이라 확률이 아니고, softmax를 거치면 다음 token의 확률 분포가 된다.
2. position index가 input과 같은 device에 있어야 하는 이유는 무엇인가?
   - pos_emb 가중치는 모델과 같은 device(MPS)에 있다. embedding은 index로 가중치의 행을 꺼내는 연산이라 index와 가중치가 같은 device에 있어야 한다. `torch.arange`는 device를 안 주면 CPU에 만들어져서 MPS 모델에서 `Passed CPU tensor to MPS op` 에러가 났다. 입력 `in_idx`는 모델과 같은 device로 옮겨져 들어오니까 `in_idx.device`를 따르면 CPU든 MPS든 맞는다.
3. 학습 전 loss가 ln(vocab_size) 근처인 이유는 무엇인가?
   - 초기화된 모델은 logits가 0 근처의 작은 값이라 softmax가 V개 token에 거의 같은 확률 1/V를 준다. cross entropy는 정답 확률의 -log라서 -log(1/V) = ln V가 된다. V=300이면 5.70이고 노트북에서는 5.939가 나왔다. 이보다 훨씬 크면 초기 logits가 너무 크거나 계산 실수가 있는지 의심할 수 있다.
4. tiny-batch overfit이 확인하는 것과 확인하지 못하는 것은 무엇인가?
   - 확인하는 것: 같은 작은 batch를 반복해서 loss가 거의 0까지 떨어지면(5.850 → 0.0030) forward → loss → backward → optimizer step이 끊김 없이 연결돼 있고, 모델이 그 batch를 외울 만큼의 표현력이 있다는 것이다.
   - 확인하지 못하는 것: 처음 보는 데이터에 일반화되는지(val loss로 봐야 함), 정답 짝이 맞는지, causal mask가 맞는지다. 정답은 무작위라 어떤 짝이든 외울 수 있어서 target을 transpose해 짝을 어긋나게 해도 5.740 → 0.0030으로 똑같이 떨어졌다. 미래 token을 보는 버그가 있어도 외우기는 오히려 쉬워지니까 이 실험으로는 못 잡는다.

## Day 8 - 2026-12-07

### 오늘 직접 구현한 것

- `prepare_for_classification`: 모든 parameter를 `requires_grad = False`로 동결 → `out_head`를 `nn.Linear(out_head.in_features, num_classes)`로 교체 → `trf_blocks[-1]`과 `final_norm`만 `requires_grad_(True)`로 다시 풀고 model 반환
- `last_token_logits`: `model(input_batch)`로 logits `(B, T, 2)`를 구하고, `(input_batch != pad_token_id).sum(dim=1) - 1`에 `clamp(min=0)`을 건 값을 샘플별 마지막 유효 위치로 씀. `logits[torch.arange(B, device=...), last]`로 `(B, 2)`를 뽑음
- 노트북 Day 8 셀 실행: Smoke backbone 분류, Light 사전 학습, Light backbone 분류. Basic은 안 돌림 (`RUN_BASIC = False`)

### 오늘 확인한 shape와 수식

- 입력/출력 shape (Light config, T=64, C=128):
  - 분류 전: `(B, T)` → ... → final_norm `(B, T, 128)` → out_head `(B, T, 1000)`
  - 분류 후: out_head가 `Linear(128, 2)`라서 `(B, T, 2)` → `last_token_logits` → `(B, 2)`. 라벨 `(B,)`와 cross entropy
- parameter 수. head를 바꾸면 전체가 줄어듦 (원래 out_head는 bias 없는 128×1000 = 128,000개, 새 head는 128×2 + 2 = 258개)

  | | 전체 (head 교체 후) | 학습 가능 | 마지막 block | final_norm | 새 head |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Smoke | 121,090 | 50,050 | 49,792 | 128 | 130 |
  | Light | 532,482 | 198,402 | 197,888 | 256 | 258 |

- 장난감 tensor로 확인한 계산: `ids = [[4,9,2,0,0],[7,3,8,6,1],[0,0,0,0,0]]`에서 `ids != 0`의 합은 `[3, 5, 0]`, 1을 빼면 `[2, 4, -1]`, `clamp(min=0)` 하면 `[2, 4, 0]`. 전부 pad인 세 번째 샘플이 -1이면 맨 끝(pad)을 읽게 되어서 clamp가 필요함
- 반드시 성립해야 하는 조건:
  - 학습 가능한 모듈은 `trf_blocks.1`, `final_norm`, `out_head`뿐이고 gradient도 이 셋에만 생김
  - 같은 문장에 pad를 3개 붙이든 7개 붙이든 결과가 같음 (최대 차이 6e-8). 노트북 Smoke 실험에서 마지막 non-pad 위치는 True, 교재의 `[:, -1, :]`는 False
  - 전부 pad인 샘플은 위치 0의 logits를 씀
  - MPS 결과가 CPU와 같음 (최대 차이 1.2e-7). `arange`에 `device`를 준 덕분
  - 전체 테스트 `selfcheck --all` 84 passed

### 실행 결과 (노트북)

- 정확도는 `eval_iter=5`라서 평가 batch 5개만 쓴 값임. train은 80개 (batch 16), val은 320개 (batch 64) sample
- Smoke backbone 분류: train 2,000 / val 500개, max_length 32, 2 epoch, lr 5e-4, 학습 parameter 50,050 / 121,090

  | step | train loss | val loss |
  | ---: | ---: | ---: |
  | 0 | 0.700 | 0.732 |
  | 100 | 0.705 | 0.713 |
  | 200 | 0.691 | 0.699 |

  - 정확도: epoch 1 train 48.75% / val 49.69%, epoch 2 train 55.00% / val 49.69%
  - loss가 ln 2 = 0.693 근처에서 안 내려가고 val 정확도가 50%라 사실상 찍는 수준. 예측 예시 5개 중 2개 맞음
- Light 사전 학습: 10만 자, train 1,282 / val 128 sample, batch 8, 160 steps/epoch, 5 epoch, lr 3e-4, 총 20초
  - train loss 7.094 → 5.458, val loss 7.063 → 5.633 (ln 1000 = 6.908)
  - greedy 생성은 문장이 되지 않고 "이는", "정말", "ㅋㅋ", "OOO" 같은 자주 나온 말을 이어 붙임
- Light backbone 분류: train 4,000 / val 800개, max_length 64, 3 epoch, lr 5e-4, 학습 parameter 198,402 / 532,482

  | epoch | train loss (마지막 기록) | val loss (마지막 기록) | train 정확도 | val 정확도 |
  | ---: | ---: | ---: | ---: | ---: |
  | 1 | 0.719 | 0.697 | 50.00% | 56.56% |
  | 2 | 0.638 | 0.706 | 65.00% | 56.88% |
  | 3 | 0.549 | 0.690 | 77.50% | 59.69% |

  - 처음 0.865 / 0.812에서 시작. 3 epoch에 train loss는 0.549까지 내려가는데 val loss는 0.68~0.74에서 오르내림. 시작 이후 val loss가 가장 낮았던 건 step 150의 0.678, 가장 높았던 건 step 650의 0.742
  - 예측 예시 5개 중 3개 맞음. 5개 중 4개를 "긍정"으로 예측

### 막힌 지점과 해결 과정

- 구현 중에는 막힌 곳이 없었음. 두 함수 모두 첫 시도에 통과 (`prepare_for_classification` 3개, 전체 11개)
- 노트북 결과를 보다가 발견한 것:
  - Smoke 분류가 우연 수준(49.69%)인 것과 Light가 59.69%인 것: Smoke backbone은 5천 자 1 epoch, Light backbone은 10만 자 5 epoch 사전 학습만 했음. backbone이 약해서 head와 마지막 block만으로는 감성을 거의 못 가르는 것으로 보이지만, 원인을 따로 실험해 확인하지는 않음
  - Light 생성 결과가 셀마다 달랐음. 마무리 셀의 "greedy"(`temperature=0.0`)와 선택 심화 셀의 greedy 출력이 서로 다름. `generate`가 `model.eval()`을 부르지 않아서 학습 직후 model이 train 모드로 남아 있고, `drop_rate=0.1`이라 dropout이 켜진 채 생성됨. AI가 같은 checkpoint로 train 모드 3번, eval 모드 3번을 돌려 보니 train 모드는 3번 모두 다르고 eval 모드는 3번 모두 같음. Smoke는 `drop_rate=0.0`이라 영향이 없었음
- 해결 또는 다음 확인 항목:
  - 생성할 때는 `model.eval()`을 먼저 부르고 재현하고 싶은 결과를 기록
  - 정확도가 일부 sample 기준이라 숫자의 흔들림이 큼. 정확히 비교하려면 `eval_iter`를 키우거나 val 전체로 계산해야 함

### 참고 기록

| 출처(교재·동료·AI) | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| AI (Claude) | Day 8에서 구현할 것 설명 (함수 2개, 노트북 셀 순서, 동결·교체 순서, 마지막 non-pad를 쓰는 이유) | Day 8 테스트 11개 통과, `selfcheck --all` 84 passed |
| AI (Claude) | `prepare_for_classification` 쓰는 법: `requires_grad`, `in_features`, `Sequential`의 음수 인덱스 (장난감 모듈로 시연) | 테스트 3개 통과, Light config에서 학습 가능한 이름과 parameter 수(198,402) 확인 (AI가 실행해 보여 줌) |
| AI (Claude) | `last_token_logits` 쓰는 법: non-pad 개수 세기, `clamp`, 인덱스 두 개로 샘플별 위치 뽑기 (장난감 tensor로 시연) | 테스트 11개 통과, 손으로 `stack`한 결과와 차이 0, pad 길이 불변, gradient 흐름, MPS 비교 (AI가 실행해 보여 줌) |
| AI (Claude) | 노트북 결과 해석 (Smoke 정확도, Light 생성이 셀마다 다른 이유) | 같은 checkpoint로 train/eval 모드 생성을 3번씩 비교 (AI가 실행해 보여 줌) |

구현 코드는 모두 직접 작성함.

### 코드 없이 답할 질문 3개

1. 문장 분류에서 마지막 non-pad token을 사용하는 이유는 무엇인가?
   - GPT는 causal이라 위치 i는 0..i까지만 본다. 마지막 유효 token 위치는 문장 전체를 보면서 아직 pad는 보지 않은 위치다. 그 뒤의 pad 위치는 pad token 입력까지 섞인 값이라 같은 문장이어도 pad를 몇 개 붙였느냐에 따라 값이 달라진다. 교재의 `[:, -1, :]`는 문장이 max_length보다 짧으면 항상 pad 자리를 읽는다. 노트북에서 같은 문장에 pad를 2개, 8개 붙였을 때 마지막 non-pad 위치는 같고(True) `[:, -1, :]`는 달랐다(False).
2. out_head를 분류용 Linear로 바꾼 뒤 일부 층만 학습하는 이유는 무엇인가?
   - 사전 학습한 out_head는 V개 token용이라 2개 class에는 쓸 수 없고, 새 Linear는 무작위 초기값이라 학습해야 한다. 나머지는 사전 학습으로 얻은 표현을 지키려고 동결한다. 학습 parameter가 줄어서 빠르고, 라벨 데이터가 적을 때 이미 배운 것이 망가지거나 과적합되는 것도 줄어든다. 마지막 block과 final_norm은 head에 들어가는 표현을 분류에 맞게 조금 조정하려고 같이 푼다. Light에서는 전체 532,482개 중 198,402개만 학습했다.
3. 사전 학습 loss와 감성 분류 loss의 목적은 어떻게 다른가?
   - 사전 학습 loss는 모든 위치에서 "다음 token이 V개 중 무엇인가"를 맞히는 cross entropy다. 레이블 없는 텍스트에서 정답(다음 token)을 얻고 위치 B×T개가 모두 loss에 들어간다. 학습 전 값은 ln V다. 감성 분류 loss는 문장 하나당 마지막 유효 위치 하나의 logits로 "긍정/부정 중 무엇인가"를 맞히는 cross entropy이고, 사람이 붙인 라벨이 필요하다. 학습 전 값은 ln 2 = 0.693이다. Smoke 분류가 0.69~0.70에서 안 내려간 것은 우연 수준으로 찍고 있다는 뜻이다.
