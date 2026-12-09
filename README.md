# Mini GPT

### 적은 파라미터가 항상 더 효율적일까?

**Decoder-only GPT 직접 구현 | LoRA · DoRA | Fine-tuning Trade-off 검증**

`Python` `PyTorch` `Transformer` `BPE` `LoRA` `DoRA` `NSMC`

---

## 01. 프로젝트 소개

### LLM은 어떻게 문맥을 이해하고 특정 작업에 특화될까?

Tokenizer부터 사전 학습, 감성 분류 Fine-tuning까지
Mini GPT의 전체 동작 과정을 직접 구현했다.

```mermaid
flowchart LR
    A[Raw Text] --> B[BPE Tokenizer]
    B --> C[Embedding]
    C --> D[Transformer]
    D --> E[Pre-training]
    E --> F[Fine-tuning]
    F --> G[감성 분류]
```

| 핵심 구현 | 구현 내용 |
|---|---|
| Tokenization | Byte-Level BPE |
| 문맥 표현 | Multi-Head Attention, Causal Masking |
| 모델 구조 | Decoder-only Transformer |
| 사전 학습 | Next Token Prediction |
| 미세 조정 | NSMC 영화 리뷰 감성 분류 |

### Fine-tuning 과정에서 생긴 의문

Day 8 과제에서는 사전 학습된 Backbone의 대부분을 Freeze하고,
마지막 Transformer Block과 Final LayerNorm, Classification Head만 학습하도록 구현했다.
이 학습 범위는 과제에서 제시한 방식이었다.

```mermaid
flowchart LR
    A[Embedding] --> B[Block 1]
    B --> C[Block 2]
    C --> D[Final Norm]
    D --> E[Head]

    classDef frozen fill:#e5e7eb,stroke:#9ca3af,color:#374151
    classDef trainable fill:#dcfce7,stroke:#16a34a,color:#166534

    class A,B frozen
    class C,D,E trainable
```

> 회색: Freeze · 초록색: Trainable (Light 모델 기준, 2 Layers. Basic은 4 Layers 중 마지막 Block만 학습)

> 그런데 왜 마지막 Transformer Block만 학습하는 것일까?
> 전체 가중치를 학습하는 것과 어떤 차이가 있을까?

---

## 02. 문제 인식 및 가설

### 학습 범위에 따라 어떤 차이가 발생할까?

먼저 학습 범위만 바꿔 세 가지 방식을 비교했다.
(06절 실험과 같은 조건, Seed 3개 평균)

| 비교 항목 | Head-only | Partial FT (Day 8) | Full FT |
|---|:---:|:---:|:---:|
| Embedding | 동결 | 동결 | 학습 |
| 앞쪽 Block | 동결 | 동결 | 학습 |
| 마지막 Block | 동결 | 학습 | 학습 |
| Final Norm · Head | 학습 | 학습 | 학습 |
| 학습 파라미터 (Light / Basic) | 514 / 770 | 198,402 / 445,058 | 532,482 / 2,378,498 |
| Val Accuracy (Light / Basic) | 56.83% / 55.96% | 61.67% / 60.67% | **63.96% / 65.00%** |
| Step 시간 (Light / Basic) | 20.3 / 110.1 ms | 30.3 / 136.9 ms | 42.5 / 187.2 ms |
| Peak Memory (Light / Basic) | 12.6 / 50.0 MB | 26.8 / 91.3 MB | 50.9 / 317.7 MB |

- 학습 범위가 넓어질수록 정확도는 올랐지만, 학습 시간과 메모리도 함께 늘었다.
- Full Fine-tuning은 가장 정확했지만 Partial보다 시간이 약 1.4배, 메모리가 1.9~3.5배 들었다.
- Partial Fine-tuning은 비용을 크게 줄였지만 Full보다 정확도가 2.3%p(Light) · 4.3%p(Basic) 낮았다.

처음에는 이 비용 증가가 학습 파라미터에 비례하는 Gradient와 Optimizer State 때문이라고 예상했다.

```mermaid
flowchart LR
    A[학습 파라미터 증가] --> B[Gradient 관리 비용]
    A --> C[Optimizer State 증가]
    B --> D[학습 비용 증가]
    C --> D
```

그렇다면 Block 전체를 학습하지 않고, 기존 가중치는 그대로 둔 채
가중치의 변화량만 적은 파라미터로 학습할 수 있지 않을까?

### Hypothesis

> 더 적은 파라미터를 학습하면서 Full Fine-tuning과 비슷한
> 분류 성능을 유지할 수 있다면 더욱 효율적이지 않을까?

이를 검증하기 위해 두 가지 PEFT 기법을 탐색했고,
위의 세 가지 방식과 같은 조건에서 함께 비교했다.

| 기술 | 도입 목적 |
|---|---|
| **LoRA** | 적은 파라미터로 가중치 변화량만 학습 |
| **DoRA** | 크기와 방향을 분리해 저차원 학습의 표현 능력 보완 |

---


## 03. LoRA — 기존 가중치를 변경하지 않고 학습한다면?

### Low-Rank Adaptation

기존 가중치는 동결하고, 두 개의 작은 행렬을 통해
가중치의 변화량만 학습한다.

```mermaid
flowchart LR
    X[Input] --> W["기존 W<br/>128 × 128"]
    X --> A["Matrix A<br/>4 × 128"]
    A --> B["Matrix B<br/>128 × 4"]
    B --> S[Scaling]
    W --> ADD((+))
    S --> ADD
    ADD --> Y[Output]

    classDef frozen fill:#e5e7eb,stroke:#9ca3af,color:#374151
    classDef trainable fill:#dcfce7,stroke:#16a34a,color:#166534

    class W frozen
    class A,B trainable
```

$$
W' = W + \frac{\alpha}{r}BA
$$

### 학습 파라미터 감소 효과

| 기존 Linear | LoRA (Rank 4) |
|:---:|:---:|
| 128 × 128 | (4 × 128) + (128 × 4) |
| **16,384개** | **1,024개** |

### 93.75% 감소

> 실험에 사용한 Light 모델(Embedding 128)의 Query Linear 하나를 기준으로 계산한 수치

**Trade-off**

Rank가 작아질수록 학습 파라미터는 감소하지만,
표현할 수 있는 가중치 변화에도 제약이 발생한다.

---

## 04. DoRA — 가중치의 크기와 방향을 분리한다면?

### Weight-Decomposed Low-Rank Adaptation

LoRA를 활용하여 가중치의 방향을 조절하고,
별도의 파라미터를 통해 크기를 학습한다.

```mermaid
flowchart LR
    W[기존 가중치 W] --> ADD((+))
    AB[LoRA 변화량 BA] --> ADD
    ADD --> D[Direction 정규화]
    D --> M((×))
    MAG[Magnitude] --> M
    M --> OUT[최종 가중치]

    classDef frozen fill:#e5e7eb,stroke:#9ca3af,color:#374151
    classDef direction fill:#dcfce7,stroke:#16a34a,color:#166534
    classDef magnitude fill:#dbeafe,stroke:#2563eb,color:#1e40af

    class W frozen
    class AB,D direction
    class MAG magnitude
```

$$
W' = m \cdot
\frac{W + \frac{\alpha}{r}BA}
{\left\|W + \frac{\alpha}{r}BA\right\|}
$$

> PyTorch Linear 가중치의 각 행을 기준으로 정규화한다.

<!-- Magnitude와 Direction의 차이를 보여주는 벡터 이미지 삽입 -->

### LoRA vs DoRA

| | LoRA | DoRA |
|---|:---:|:---:|
| 기존 가중치 | Freeze | Freeze |
| 방향 조절 | Low-Rank 변화량 | 정규화된 Low-Rank 변화 |
| Magnitude | - | 별도 학습 |
| 학습 파라미터 | 1,024개 | 1,152개 |

> Linear 크기 128 × 128, Rank 4, Linear 계층 하나 기준. DoRA는 가중치의 행(출력 뉴런)마다 Magnitude 1개(128개)를 더 학습한다. 별도의 Embedding은 없다.

**Trade-off**

추가적인 파라미터와 정규화 연산을 감수하면서
가중치 변화의 표현 능력을 보완한다.

---

## 05. 구현 및 실험 설계

### 동일한 모델, 서로 다른 학습 방식

```mermaid
flowchart TD
    A[Pre-trained Mini GPT]

    A --> B[Full Fine-tuning]
    A --> C[LoRA]
    A --> D[DoRA]

    B --> B1[전체 가중치 학습]
    C --> C1[A, B 학습]
    D --> D1[A, B, Magnitude 학습]

    B1 --> E[NSMC 감성 분류]
    C1 --> E
    D1 --> E

    E --> F[Benchmark]

    classDef full fill:#e5e7eb,stroke:#64748b,color:#374151
    classDef lora fill:#dcfce7,stroke:#16a34a,color:#166534
    classDef dora fill:#dbeafe,stroke:#2563eb,color:#1e40af

    class B,B1 full
    class C,C1 lora
    class D,D1 dora
```

기존 Mini GPT 구조와 학습 파이프라인을 유지하고
학습 대상과 가중치 변화 방식을 변경한다.

`attention.py`, `model.py`, `finetune.py`는 수정하지 않았다.
Attention의 `W_query`, `W_value` Linear를 Adapter로 바꿔 끼우는 방식으로 적용한다.

| 파일 | 역할 |
|---|---|
| [`src/adapters/lora.py`](src/adapters/lora.py) | `LoRALinear` — A(작은 난수), B(0) 초기화, `W + (α/r)BA` |
| [`src/adapters/dora.py`](src/adapters/dora.py) | `DoRALinear` — Magnitude를 행 norm으로 초기화, 방향 정규화 |
| [`src/adapters/inject.py`](src/adapters/inject.py) | `prepare_model(mode)` — 전체 동결 → Head 교체 → 학습 범위 설정·Adapter 주입 |
| [`experiments/peft_benchmark.py`](experiments/peft_benchmark.py) | 같은 조건으로 학습·평가하고 시간·결과를 json으로 기록 |
| [`experiments/memory_profile.py`](experiments/memory_profile.py) | PyTorch 메모리 프로파일러로 학습 step의 peak 메모리 구성 측정 |

### 비교한 학습 방식

| 학습 방식 | 학습 대상 (모든 방식에서 분류 Head와 Final LayerNorm은 학습) |
|---|---|
| Head-only | Head + Final LayerNorm |
| Partial Fine-tuning | + 마지막 Transformer Block 전체 (기존 Day 8 방식) |
| Full Fine-tuning | 모델 전체 (Embedding 포함) |
| LoRA | + 모든 Block의 Query·Value에 A, B (Rank 4, α = 8) |
| DoRA | + 모든 Block의 Query·Value에 A, B, Magnitude (Rank 4, α = 8) |

### 실험 조건

| 통제 변수 | 검증 지표 |
|---|---|
| 동일한 사전 학습 Checkpoint (`light_ckpt.pth`, `basic_ckpt.pth`) | Trainable Parameters |
| 동일한 NSMC 데이터 분할 (학습 4,000 / 검증 800 / 테스트 800) | Classification Accuracy |
| 동일한 학습 조건 (AdamW, lr 5e-4, weight decay 0.1, batch 16, 3 epoch) | Training Time |
| 동일한 Device 및 dtype (로컬 CPU, float32) | Memory Usage |

- Random Seed 3개(123, 124, 125)로 반복해 평균 ± 표준편차로 비교한다.
- 기존 Day 8 결과(Light 검증 478/800 = 59.75%, 로컬 CPU)를 같은 조건에서 그대로 재현한 뒤 비교했다.
  Basic은 기존 기록이 Colab T4 GPU 결과(500/800)여서 CPU에서는 488/800으로 12개 차이가 났다.

### 구현 검증

| 테스트 | 결과 |
|---|:---:|
| Adapter 적용 전후 초기 출력 일치 (Linear 단위, GPT 전체) | 통과 |
| 기존 가중치 동결 및 Gradient 전달 | 통과 |
| DoRA Magnitude 및 Direction 검증 | 통과 |
| Mini GPT 통합 및 회귀 테스트 (기존 Day 2~8 테스트 포함) | 통과 (124 / 124) |

---

## 06. 실험 결과 — 파라미터 감소가 실제 효율성으로 이어졌을까?

> 정확도와 학습 시간은 Seed 3개의 평균 ± 표준편차다. Peak Memory는 학습 방식별 1회 측정값이다.
> 원본 기록은 [`experiments/results/`](experiments/results/)에 있다.

### Experiment 1. 학습 파라미터 및 분류 성능

**Light** (Embedding 128, 2 Layers, 전체 532,482 Parameters)

| 학습 방식 | Trainable Params | 감소율 | Val Accuracy | Test Accuracy |
|---|---:|---:|---:|---:|
| Head-only | 514 | 99.90% | 56.83 ± 2.01% | 55.83 ± 1.37% |
| Partial Fine-tuning | 198,402 | 62.74% | 61.67 ± 1.73% | 62.42 ± 1.21% |
| Full Fine-tuning | 532,482 | 기준 | **63.96 ± 0.97%** | **66.25 ± 1.27%** |
| LoRA | 4,610 | 99.13% | 58.58 ± 0.81% | 59.42 ± 0.51% |
| DoRA | 5,122 | 99.04% | 58.17 ± 1.19% | 58.50 ± 0.63% |

**Basic** (Embedding 192, 4 Layers, 전체 2,378,498 Parameters)

| 학습 방식 | Trainable Params | 감소율 | Val Accuracy | Test Accuracy |
|---|---:|---:|---:|---:|
| Head-only | 770 | 99.97% | 55.96 ± 2.77% | 54.79 ± 2.53% |
| Partial Fine-tuning | 445,058 | 81.29% | 60.67 ± 0.38% | 62.12 ± 0.70% |
| Full Fine-tuning | 2,378,498 | 기준 | **65.00 ± 0.94%** | **66.42 ± 0.69%** |
| LoRA | 13,058 | 99.45% | 59.33 ± 0.26% | 60.58 ± 1.16% |
| DoRA | 14,594 | 99.39% | 59.04 ± 0.31% | 60.29 ± 1.42% |

| Light | Basic |
|:---:|:---:|
| ![Accuracy vs Trainable Parameters (Light)](experiments/results/figures/accuracy_vs_params_light.png) | ![Accuracy vs Trainable Parameters (Basic)](experiments/results/figures/accuracy_vs_params_basic.png) |

- LoRA는 학습 파라미터를 99% 이상 줄였지만 Full Fine-tuning보다 검증 정확도가 **5.4%p(Light) · 5.7%p(Basic)** 낮았다.
- 학습 파라미터가 수십 배 많은 Partial Fine-tuning(마지막 Block 전체)도 LoRA보다 높았다 (Light 3.1%p, Basic 1.3%p).
- DoRA는 두 규모 모두 LoRA와 차이가 표준편차 범위 안에 있었다. 크기와 방향을 분리한 효과는 이 조건에서 나타나지 않았다.
- 모델이 커져도(Light → Basic) Full Fine-tuning과 LoRA의 정확도 차이는 줄지 않았다.

### Experiment 2. 실제 학습 비용

| 학습 방식 | Step 시간 (Light / Basic) | 3 Epoch 학습 시간 (Light / Basic) | Peak Memory (Light / Basic) |
|---|---:|---:|---:|
| Head-only | 20.3 / 110.1 ms | 15.2 / 82.6 s | 12.6 / 50.0 MB |
| Partial Fine-tuning | 30.3 / 136.9 ms | 22.8 / 102.7 s | 26.8 / 91.3 MB |
| Full Fine-tuning | 42.5 / 187.2 ms | 31.9 / 140.4 s | 50.9 / 317.7 MB |
| LoRA | 38.8 / 173.9 ms | 29.1 / 130.4 s | 38.7 / 251.4 MB |
| DoRA | 42.5 / 184.7 ms | 31.9 / 138.6 s | 39.3 / 254.2 MB |

> - 학습 시간: 평가 시간을 제외한 학습 step(forward · backward · optimizer)만 측정
> - Peak Memory: PyTorch 메모리 프로파일러로 측정한 학습 step의 최대 메모리 (batch 16, CPU)

![Peak Memory Breakdown](experiments/results/figures/memory_breakdown.png)

| Light | Basic |
|:---:|:---:|
| ![Training Step Time (Light)](experiments/results/figures/cost_light.png) | ![Training Step Time (Basic)](experiments/results/figures/cost_basic.png) |

| Full 대비 (Light / Basic) | 학습 파라미터 | Step 시간 | Peak Memory |
|---|---:|---:|---:|
| LoRA | −99.1% / −99.5% | −8.8% / −7.1% | −24.0% / −20.9% |
| DoRA | −99.0% / −99.4% | ±0% / −1.3% | −22.9% / −20.0% |
| Partial Fine-tuning | −62.7% / −81.3% | −28.6% / −26.9% | −47.3% / −71.3% |

- LoRA는 학습 파라미터를 99% 이상 줄였지만, 학습 시간은 7~9%, 메모리는 21~24%만 줄었다. DoRA는 학습 시간이 거의 줄지 않았다.
- Partial Fine-tuning은 파라미터 감소율이 더 낮은데도 시간과 메모리를 더 많이 줄였다.

### Experiment 3. Rank에 따른 성능 변화

![Rank Sweep](experiments/results/figures/rank_sweep_light.png)

**Light**, 모든 Block의 Query · Value에 적용, α / r = 2로 고정

| Rank | LoRA Params | LoRA Accuracy | DoRA Params | DoRA Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 1,538 | 57.17 ± 0.95% | 2,050 | 57.08 ± 0.88% |
| 2 | 2,562 | 56.88 ± 0.82% | 3,074 | 56.71 ± 0.71% |
| 4 | 4,610 | 58.58 ± 0.81% | 5,122 | 58.17 ± 1.19% |
| 8 | 8,706 | 58.38 ± 1.35% | 9,218 | 58.25 ± 1.54% |

> Accuracy는 검증 800개 기준. 비교: Partial 61.67%, Full 63.96%

- Rank를 8배 늘려도 정확도는 56.7~58.6% 사이에 머물렀고, Full Fine-tuning과의 차이는 줄지 않았다.

### Result Analysis

**파라미터 효율성과 실제 학습 효율성은 동일한가? → 이번 실험에서는 아니었다.**

| 분석 관점 | 확인한 내용 |
|---|---|
| 모델 규모 | Full Fine-tuning에서 학습 파라미터에 비례하는 메모리(Gradient + Optimizer State)는 Basic의 peak 시점 기준 약 19MB로 전체 peak(318MB)의 6%였다. PEFT가 줄일 수 있는 부분 자체가 작다. |
| 연산 비용 | 메모리의 대부분(Basic Full 기준 약 85%)은 역전파를 위해 저장하는 Activation이었다. Adapter를 모든 Block에 넣으면 역전파가 첫 Block까지 내려가야 해서 Activation이 크게 줄지 않는다 (Basic 270MB → 222MB). DoRA는 매 step 전체 가중치를 다시 만들고 정규화하는 연산이 추가되어, 학습 시간이 Full Fine-tuning과 거의 같았다. |
| 표현 능력 | Rank 1~8 사이에서 정확도가 거의 변하지 않았다. 성능 차이의 원인이 Rank(저차원)보다는 적용 범위(Query · Value만 변경) 또는 학습률에 있을 가능성이 있다. 이 부분은 추가 실험으로 확인하지 않았다. |

**한계**

- 학습률을 Partial Fine-tuning 기준(5e-4)으로 통일했다. LoRA는 일반적으로 더 큰 학습률을 사용하므로, 학습률을 조정하면 정확도 차이가 줄어들 수 있다.
- 검증·테스트 각 800개의 부분 집합으로 평가했다. 이 크기에서 정확도의 표준오차는 약 1.7%p다.
- 메모리는 CPU 프로파일러로 측정했다. GPU에서는 할당 방식이 달라 절대값이 다를 수 있다.

---

## 07. 결론 — 좋은 기술이 항상 적합한 기술일까?

### Before

> 학습 파라미터를 줄이면서 비슷한 성능을 얻는다면
> Full Fine-tuning보다 효율적일 것이다.

### After

> 우리 Mini GPT에서는 학습 파라미터를 99% 줄여도
> 학습 시간은 7~9%, 메모리는 21~24%만 줄었고(LoRA), 정확도는 5%p 이상 낮아졌다.
>
> 모델이 작아서 Full Fine-tuning의 비용을 충분히 감당할 수 있었고,
> 비용을 줄이는 것이 목적이라면 Adapter보다 학습 범위를 좁히는
> Partial Fine-tuning이 더 효과적이었다.

처음의 의문("왜 마지막 Block만 학습할까?")에 대한 답도 여기서 얻었다.
Day 8의 Partial Fine-tuning은 Full 대비 정확도를 2~4%p 내주는 대신
학습 시간을 약 27~29%, 메모리를 47~71% 줄인, 비용 대비 균형이 좋은 방식이었다.

| 기술 선택 기준 | 고려해야 할 요소 | 이번 실험의 결과 |
|---|---|---|
| 모델 규모 | 전체 가중치 학습 비용을 감당할 수 있는가? | Full Fine-tuning도 peak 메모리 318MB(Basic)로 충분히 감당 가능 |
| 분류 성능 | 파라미터 감소에 따른 성능 저하는 어느 정도인가? | LoRA · DoRA는 Full 대비 5%p 이상 낮음 |
| 학습 효율성 | 실제 시간과 메모리 비용이 감소하는가? | 파라미터 −99%에도 시간 −7~9%, 메모리 −21~24% |

PEFT가 이점을 보이는 상황은 따로 있다. 모델이 너무 커서 가중치 사본과 Optimizer State를
메모리에 둘 수 없을 때, 그리고 작업마다 작은 Adapter(Light 기준 22KB, Full은 2MB)만
저장하고 교체해야 할 때다.

---

### Key Takeaway

**파라미터 효율성이 반드시 학습 효율성을 의미하는 것은 아니다.**

기술 자체의 장점보다 모델의 규모와 목적,
학습 환경에 맞는 기술을 선택하는 것이 중요하다.

---

## References

- 밑바닥부터 만들면서 배우는 LLM
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://proceedings.mlr.press/v235/liu24bn.html)
- [NSMC: Naver Sentiment Movie Corpus](https://github.com/e9t/nsmc)