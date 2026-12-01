# mini GPT Lab 협업 규칙

과제 규칙(과제 문서 2장 "코드 관리")을 우리 팀 방식으로 정리한 문서입니다.

- 핵심 TODO는 **팀원 모두가 각자 자기 브랜치에서 전부** 구현합니다. 파일별로 나눠 맡지 않습니다.
- 서로의 구현을 PR로 리뷰한 뒤, **팀이 고른 구현 하나만** `main`에 병합합니다.
- `main`에는 직접 push하지 않습니다.

## 팀원 이니셜

| 이름 | 이니셜 |
|------|--------|
| 김영민 | ym |
| 백찬 | bc |
| 김민희 | mh |

## 브랜치

```
main                      ← 팀이 고른 구현만 들어가는 최종본
 └─ ym/dev                ← 개별 브랜치 (사람당 1개, 자기 구현 전체)
     └─ ym/day2-bpe       ← 작업 브랜치 (Day마다 1개)
```

| 종류 | 이름 | 예 |
|------|------|----|
| 개별 브랜치 | `이니셜/dev` | `ym/dev`, `bc/dev`, `mh/dev` |
| 작업 브랜치 | `이니셜/day번호-주제` | `ym/day2-bpe`, `mh/day5-mha` |

Day 1은 개념 학습과 환경 준비만 하므로 작업 브랜치가 없습니다. Day별 작업 브랜치 이름은 아래를 씁니다.

| Day | 브랜치 주제 | 구현 파일 | 테스트 |
|-----|-------------|-----------|--------|
| 2 | `day2-bpe` | `src/bpe.py` | `tests/test_bpe.py` |
| 3 | `day3-dataset` | `src/dataset.py` | `tests/test_dataset.py` |
| 4 | `day4-attention` | `src/attention_practice.py` | `tests/test_attention_practice.py` |
| 5 | `day5-mha` | `src/attention.py` | `tests/test_attention.py` |
| 6 | `day6-block` | `src/model.py` (LayerNorm, FeedForward, TransformerBlock) | `tests/test_model.py` |
| 7 | `day7-gpt` | `src/model.py`, `src/train.py` | `tests/test_model.py`, `tests/test_train.py` |
| 8 | `day8-finetune` | `src/finetune.py` | `tests/test_finetune.py` |

- 개별 브랜치는 처음에 `main`에서 한 번 만든다
  ```bash
  git switch main && git pull
  git switch -c ym/dev && git push -u origin ym/dev
  ```
- 작업 브랜치는 **자기 개별 브랜치에서** 딴다
  ```bash
  git switch ym/dev && git pull
  git switch -c ym/day2-bpe
  ```
- `main`, 남의 개별 브랜치에 직접 push 금지

## 통합 규칙

1. **작업 브랜치 → 개별 브랜치**: Day 구현이 끝나면 PR을 올려 자기 `이니셜/dev`에 merge
   - 셀프 merge 가능
   - **현재 Day 테스트와 앞선 Day에서 통과한 테스트**가 모두 통과해야 함 (아래 "테스트" 참고)
   - merge 후 작업 브랜치 삭제
2. **개별 브랜치 → main (Day 단위 리뷰)**: Day를 마치면 각자 `이니셜/dev` → `main` PR을 올린다
   - 팀원 PR을 서로 리뷰하고 코멘트를 남긴다 (정답 비교보다 "왜 이렇게 구현했는지"를 묻기)
   - 팀이 **구현 하나를 골라** 팀원 1명 이상 승인 후 merge
   - 고르지 않은 PR은 merge하지 않고 close한다. 리뷰에서 나온 내용은 REPORT.md에 반영
3. **main 최신화**: 고른 구현이 merge되면, 다음 Day를 시작하기 전에 `main`을 자기 개별 브랜치에 반영
   ```bash
   git switch ym/dev
   git pull origin main
   ```
   - 같은 함수를 각자 구현했으므로 충돌이 날 수 있다. 이미 병합된 Day의 파일은 **`main` 쪽 구현을 택해** 해결한다
     ```bash
     git checkout --theirs src/bpe.py   # 충돌난 파일마다
     git add src/bpe.py && git commit
     ```
   - 해결 후 앞선 Day 테스트를 다시 돌려 확인한다

## 테스트

처음에는 전체 테스트가 실패하는 것이 정상입니다. `pytest tests/ -v`만 반복하지 말고 **현재 Day 테스트부터** 실행합니다.

```bash
pytest tests/test_bpe.py -v                      # 현재 Day 테스트
pytest tests/test_bpe.py tests/test_dataset.py   # + 앞선 Day 테스트 (PR 전)
python tools/selfcheck.py --day 3                # 현재 Day selfcheck
```

마지막 Day가 끝나면 `python tools/selfcheck.py --all`로 전체를 확인합니다.

## 커밋

```
[이니셜] 타입: 내용
```

| 타입 | 의미 |
|------|------|
| feat | TODO 구현 |
| fix | 버그 수정 |
| test | 직접 만든 작은 입력·검증 추가/수정 |
| exp | Smoke·Light·Basic 실행, 노트북 관찰 결과 |
| docs | REPORT.md, CONVENTION.md 등 문서 |
| refactor | 동작 변화 없는 코드 정리 |

- 예: `[ym] feat: BPE get_pair_counts, merge_pair 구현`
- 예: `[mh] exp: Smoke 학습 loss 기록`

### 커밋하지 않는 것

- `data/`에 생성되는 데이터와 Basic vocabulary(`data/nsmc_bpe_vocab_basic.json`)
- checkpoint(`*.pt`, `*.pth`)
- GitHub token, 비밀번호, `.env` 등 개인 환경 파일
- 노트북은 출력(output)을 지운 뒤 커밋한다. 출력이 들어가면 diff가 커지고 충돌이 잦다

## PR

- 제목
  - 작업 → 개별: `[이니셜] Day번호 - 주제` (예: `[ym] Day2 - BPE 구현`)
  - 개별 → main: `[이니셜] Day번호 통합` (예: `[ym] Day2 통합`)
- PR을 올릴 때 **base 브랜치를 꼭 확인** (작업 브랜치 PR의 base는 `이니셜/dev`)
- 본문:
  ```
  ## 한 일
  -
  ## 확인
  - [ ] 현재 Day 테스트 통과: pytest tests/test_XXX.py
  - [ ] 앞선 Day 테스트 통과
  - [ ] python tools/selfcheck.py --day N 통과
  ## 검증한 불변조건
  - (예: causal mask 위쪽 삼각형 attention weight = 0, input·target 한 칸 shift)
  ## 참고와 AI 사용
  - 사용한 HINTS.md 단계:
  - AI에 물어본 것과 직접 검증한 방법:
  ```
- "참고와 AI 사용"은 REPORT.md 6장에 그대로 옮겨 적는다. AI로 TODO 함수 전체나 테스트 정답 코드를 생성해 붙여 넣지 않는다.
