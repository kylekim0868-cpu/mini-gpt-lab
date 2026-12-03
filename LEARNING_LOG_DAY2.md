## Day 2 - 2026-12-02

### 오늘 직접 구현한 것

- byte-level BPE의 인접 토큰 쌍 빈도 계산, 병합 및 vocabulary 학습 루프 구현을 진행함.
- GPT의 전체 구조를 복습하고 LayerNorm, Residual Connection, MLP, Output Head, Loss, Generation의 동작 과정을 노션에 정리함.
- Transformer Explainer에서 관찰한 Temperature, Top-K, Sampling이 실제 토큰 생성 과정에서 어떤 역할을 하는지 확인함.

### 오늘 확인한 shape와 수식

- 입력/출력 shape:
  - Token ID: `(B, T)`
  - Embedding: `(B, T, C)`
  - Attention Weight: `(B, H, T, T)`
  - Transformer Block: `(B, T, C)`
  - Output Head: `(B, T, V)`
  - 다음 토큰 생성에 사용하는 Logits: `(B, V)`

- 손으로 확인한 계산:
  - 인접 토큰 쌍의 빈도 계산 및 병합 과정
  - UTF-8 byte 값에 4를 더하여 기본 Token ID를 부여하는 과정
  - Softmax를 통해 Logits를 확률로 변환하고 실제 Target의 확률을 이용하여 Loss를 계산하는 과정

- 반드시 성립해야 하는 조건:
  - Pair의 빈도를 계산할 때는 겹치는 쌍도 포함하지만, 실제 병합에서는 동일한 요소를 중복해서 사용하지 않아야 함.
  - BPE의 새 Token ID는 260부터 순차적으로 부여해야 하며, 학습한 병합 순서와 encode에서 적용하는 순서가 일치해야 함.
  - encode 이후 decode를 수행하면 원본 문자열이 복원되어야 함.
  - Residual Connection에서 더하는 두 벡터의 차원이 같아야 함.

### 막힌 지점과 해결 과정

- 증상: Attention 이후 LayerNorm, Residual Connection, MLP가 어떤 순서로 연결되고 각각 어떤 역할을 하는지 명확하게 구분하기 어려웠음.
- 내가 세운 가설: 개별 수식보다 각 계층의 입력과 출력, 전달되는 정보의 변화를 중심으로 확인하면 전체 구조를 이해할 수 있을 것이라 생각함.
- 시도 1: Transformer Explainer를 참고하여 Attention 이후의 연산 과정과 Tensor 차원 변화를 단계별로 정리함.
- 시도 2: Loss 계산 과정을 이전에 구현했던 MNIST의 SoftmaxWithLoss와 비교함. GPT에서도 실제 Target에 부여한 확률을 바탕으로 Loss를 계산한다는 점을 확인함.
- 해결 또는 다음 확인 항목: 학습에서는 정답이 존재하는 각 위치의 Logits를 사용하고, 생성에서는 마지막 위치의 Logits를 사용한다는 차이를 정리함. BPE 구현에서는 리스트를 순회하며 병합할 때 인덱스 처리와 원본 리스트 변경 여부를 확인해야 함.

### 참고 기록

| 출처 | 무엇을 참고했는가 | 내 코드에서 검증한 방법 |
| --- | --- | --- |
| Transformer Explainer | GPT의 전체 구조와 토큰 생성 과정 | Temperature와 Top-K를 변경하며 결과 관찰 |
| 과제 안내 문서 | byte-level BPE의 병합 규칙과 특수 토큰 ID | 작은 입력을 기준으로 병합 과정 확인 |
| AI | LayerNorm, Residual Connection, MLP, Loss 및 Generation의 동작 원리 | Tensor 차원 변화와 수치 예시를 노션에 정리함. 실제 코드의 shape는 이후 selfcheck로 검증할 예정 |
| AI | Python 리스트 요소 삭제 방법 | BPE 병합 구현 시 리스트 순회 및 요소 처리 방법 검토 |

### 코드 없이 답할 질문들

1. 문자열을 UTF-8 byte로 변환한 뒤 BPE를 적용하는 이유는 무엇이며, BPE는 학습 과정에서 무엇을 저장하는가?
2. Pair의 빈도를 계산할 때는 겹치는 쌍을 포함하지만 실제 병합에서는 겹치는 쌍을 허용하지 않는 이유는 무엇인가?
3. GPT의 학습 과정에서는 모든 정답 위치의 Logits를 사용하고, 문장 생성 과정에서는 마지막 위치의 Logits만 사용하는 이유는 무엇인가?

### Self Check

1. byte token과 BPE merge token의 차이는 무엇인가?
2. 한글 한 글자가 3 byte인데 decode 후 원문이 복원되는 이유는 무엇인가?
3. BPE 학습은 한 번 반복할 때 무엇을 고르고 어디에 기록하며, 언제 멈추는가?