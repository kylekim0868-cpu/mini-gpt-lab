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

> ⬜ Freeze · 🟩 Trainable (Light 모델, 2 Layers 기준)

> 그런데 왜 마지막 Transformer Block만 학습하는 것일까?
> 전체 가중치를 학습하는 것과 어떤 차이가 있을까?

---

## 02. 문제 인식 및 가설

### 학습 범위에 따라 어떤 차이가 발생할까?

먼저 학습 범위만 바꿔 세 가지 방식을 비교했다.

| | Head-only | **Partial (Day 8)** | Full |
|---|:---:|:---:|:---:|
| Embedding | ⬜ | ⬜ | 🟩 |
| 앞쪽 Block | ⬜ | ⬜ | 🟩 |
| 마지막 Block | ⬜ | 🟩 | 🟩 |
| Final Norm · Head | 🟩 | 🟩 | 🟩 |

**Basic 모델 결과** (4 Layers, 238만 Parameters)

| 학습 방식 | 학습 파라미터 | 정확도 | Step 시간 | Peak Memory |
|---|---:|---:|---:|---:|
| Head-only | 770 | 56.0% | 110 ms | 50 MB |
| Partial (Day 8) | 44.5만 | 60.7% | 137 ms | 91 MB |
| Full | 237.8만 | **65.0%** | 187 ms | 318 MB |

> **학습 범위가 넓을수록 정확도는 오르지만, 시간과 메모리도 함께 늘어난다.**
> Full은 Partial보다 정확도가 4.3%p 높지만, 메모리는 3.5배를 쓴다.

<details>
<summary>Light 모델 결과 (2 Layers, 53만 Parameters)</summary>

| 학습 방식 | 학습 파라미터 | 정확도 | Step 시간 | Peak Memory |
|---|---:|---:|---:|---:|
| Head-only | 514 | 56.8% | 20 ms | 13 MB |
| Partial (Day 8) | 19.8만 | 61.7% | 30 ms | 27 MB |
| Full | 53.2만 | **64.0%** | 43 ms | 51 MB |

</details>

이 비용 증가는 학습 파라미터에 비례하는 Gradient와 Optimizer State 때문이라고 예상했다.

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

> Light 모델의 Query Linear 1개 기준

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

> 128 × 128 Linear 1개, Rank 4 기준. DoRA는 출력 뉴런마다 Magnitude를 1개씩(128개) 더 학습한다.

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

Attention의 `W_query`, `W_value` Linear 자리에 Adapter를 끼워 넣는다.

| 파일 | 역할 |
|---|---|
| [`lora.py`](src/adapters/lora.py) | `LoRALinear` — `W + (α/r)BA` |
| [`dora.py`](src/adapters/dora.py) | `DoRALinear` — Magnitude × 정규화된 Direction |
| [`inject.py`](src/adapters/inject.py) | 학습 방식별 Freeze 범위 설정 · Adapter 주입 |
| [`peft_benchmark.py`](experiments/peft_benchmark.py) | 학습 · 평가 · 시간 기록 |
| [`memory_profile.py`](experiments/memory_profile.py) | 학습 step 메모리 구성 측정 |

### 비교한 학습 방식

| 학습 방식 | 학습 대상 |
|---|---|
| Head-only | Head · Final Norm |
| Partial (Day 8) | Head · Final Norm · **마지막 Block** |
| Full | **모델 전체** |
| LoRA | Head · Final Norm · **모든 Block의 Q·V에 A, B** |
| DoRA | Head · Final Norm · **모든 Block의 Q·V에 A, B, Magnitude** |

> LoRA · DoRA: Rank 4, α = 8

### 실험 조건

| 항목 | 설정 |
|---|---|
| 모델 | Light (2 Layers) · Basic (4 Layers), 같은 사전 학습 Checkpoint |
| 데이터 | NSMC 학습 4,000 · 검증 800 · 테스트 800 |
| 학습 | AdamW · lr 5e-4 · weight decay 0.1 · batch 16 · 3 epoch |
| 환경 | CPU · float32 |
| 반복 | Seed 3개(123 · 124 · 125) 평균 |

### 테스트

| 항목 | 결과 |
|---|:---:|
| Adapter 적용 직후 출력이 기존 모델과 동일 | ✅ |
| 기존 가중치 Freeze · Gradient 전달 | ✅ |
| DoRA Magnitude · Direction 계산 | ✅ |
| 기존 Day 2~8 포함 전체 테스트 | ✅ 124 / 124 |

---

## 06. 실험 결과 — 파라미터 감소가 실제 효율성으로 이어졌을까?

### Experiment 1. 학습 파라미터 및 분류 성능

**Basic 모델** (238만 Parameters)

| 학습 방식 | 학습 파라미터 | 정확도 | Full 대비 |
|---|---:|---:|---:|
| Full | 2,378,498 (100%) | **65.0%** | — |
| Partial (Day 8) | 445,058 (18.7%) | 60.7% | −4.3%p |
| **LoRA** | **13,058 (0.55%)** | 59.3% | **−5.7%p** |
| **DoRA** | **14,594 (0.61%)** | 59.0% | **−6.0%p** |
| Head-only | 770 (0.03%) | 56.0% | −9.0%p |

| Light | Basic |
|:---:|:---:|
| ![Accuracy vs Trainable Parameters (Light)](experiments/results/figures/accuracy_vs_params_light.png) | ![Accuracy vs Trainable Parameters (Basic)](experiments/results/figures/accuracy_vs_params_basic.png) |

> **LoRA는 파라미터를 99% 줄였지만, 정확도는 Full보다 5.7%p 낮았다.**

- 파라미터가 34배 많은 Partial(Day 8)이 LoRA보다 정확했다.
- DoRA와 LoRA는 정확도가 사실상 같았다.
- 모델이 커져도(Light → Basic) Full과의 차이는 그대로였다.

<details>
<summary>Light 모델 결과 · 평균 ± 표준편차 · 테스트 정확도</summary>

| 학습 방식 | 학습 파라미터 | 검증 정확도 | 테스트 정확도 | Full 대비 |
|---|---:|---:|---:|---:|
| Full | 532,482 (100%) | **63.96 ± 0.97%** | **66.25 ± 1.27%** | — |
| Partial (Day 8) | 198,402 (37.3%) | 61.67 ± 1.73% | 62.42 ± 1.21% | −2.3%p |
| LoRA | 4,610 (0.87%) | 58.58 ± 0.81% | 59.42 ± 0.51% | −5.4%p |
| DoRA | 5,122 (0.96%) | 58.17 ± 1.19% | 58.50 ± 0.63% | −5.8%p |
| Head-only | 514 (0.10%) | 56.83 ± 2.01% | 55.83 ± 1.37% | −7.1%p |

Basic

| 학습 방식 | 검증 정확도 | 테스트 정확도 |
|---|---:|---:|
| Full | **65.00 ± 0.94%** | **66.42 ± 0.69%** |
| Partial (Day 8) | 60.67 ± 0.38% | 62.12 ± 0.70% |
| LoRA | 59.33 ± 0.26% | 60.58 ± 1.16% |
| DoRA | 59.04 ± 0.31% | 60.29 ± 1.42% |
| Head-only | 55.96 ± 2.77% | 54.79 ± 2.53% |

</details>

### Experiment 2. 실제 학습 비용

**Basic 모델, Full 대비**

| 학습 방식 | 학습 파라미터 | Step 시간 | Peak Memory |
|---|---:|---:|---:|
| Full | 100% | 187 ms | 318 MB |
| **LoRA** | **−99.5%** | 174 ms (**−7%**) | 251 MB (**−21%**) |
| **DoRA** | **−99.4%** | 185 ms (**−1%**) | 254 MB (**−20%**) |
| Partial (Day 8) | −81.3% | 137 ms (−27%) | 91 MB (−71%) |
| Head-only | −99.97% | 110 ms (−41%) | 50 MB (−84%) |

> **파라미터 −99% → 시간 −7%, 메모리 −21%**
> 파라미터를 덜 줄인 Partial이 시간과 메모리는 훨씬 많이 줄였다.

![Peak Memory Breakdown](experiments/results/figures/memory_breakdown.png)

| Light | Basic |
|:---:|:---:|
| ![Training Step Time (Light)](experiments/results/figures/cost_light.png) | ![Training Step Time (Basic)](experiments/results/figures/cost_basic.png) |

<details>
<summary>Light 모델 결과 · 3 Epoch 학습 시간 · 측정 방식</summary>

| 학습 방식 | Step 시간 | Peak Memory |
|---|---:|---:|
| Full | 42.5 ms | 50.9 MB |
| LoRA | 38.8 ms (−8.8%) | 38.7 MB (−24.0%) |
| DoRA | 42.5 ms (±0%) | 39.3 MB (−22.9%) |
| Partial (Day 8) | 30.3 ms (−28.6%) | 26.8 MB (−47.3%) |
| Head-only | 20.3 ms (−52.3%) | 12.6 MB (−75.2%) |

3 Epoch 학습 시간 (Light / Basic)

| Full | LoRA | DoRA | Partial | Head-only |
|:---:|:---:|:---:|:---:|:---:|
| 31.9 / 140.4 s | 29.1 / 130.4 s | 31.9 / 138.6 s | 22.8 / 102.7 s | 15.2 / 82.6 s |

- Step 시간: forward · backward · optimizer만 측정 (평가 제외), Seed 3개 평균
- Peak Memory: PyTorch 메모리 프로파일러, batch 16, 학습 방식별 1회 측정

</details>

### Experiment 3. Rank에 따른 성능 변화

![Rank Sweep](experiments/results/figures/rank_sweep_light.png)

**Light 모델**, α / r = 2 고정

| Rank | LoRA | DoRA |
|---:|---:|---:|
| 1 | 57.2% | 57.1% |
| 2 | 56.9% | 56.7% |
| 4 | 58.6% | 58.2% |
| 8 | 58.4% | 58.3% |
| *Partial (Day 8)* | *61.7%* | |
| *Full* | *64.0%* | |

> **Rank를 8배 늘려도 정확도는 57~59%에 머물렀다.**

### Result Analysis

**파라미터 효율성 = 학습 효율성? → 이 모델에서는 아니었다.**

| | 원인 |
|---|---|
| **줄일 수 있는 몫이 작다** | 학습 파라미터에 비례하는 메모리(Gradient + Optimizer State)는 Full의 peak 318MB 중 **약 19MB(6%)** |
| **메모리 대부분은 Activation** | Full peak의 **약 85%**. Adapter가 모든 Block에 있으면 역전파가 첫 Block까지 내려가 Activation이 크게 줄지 않는다 (270 → 222MB) |
| **DoRA는 연산이 더 든다** | 매 step 가중치를 다시 만들고 정규화해 Full과 학습 시간이 비슷하다 |
| **Rank는 병목이 아니다** | Rank 1~8의 정확도가 비슷하다. 적용 범위(Q·V만)나 학습률이 더 큰 요인일 수 있다 |

**다음 단계**

- LoRA에 맞는 더 큰 학습률 적용 (이번 실험은 lr 5e-4로 통일)
- Q·V 외에 K·O·FFN까지 적용 범위 확대
- 평가 데이터 확대 (검증 800개의 표준오차 약 1.7%p)

---

## 07. 결론 — 좋은 기술이 항상 적합한 기술일까?

| Before | After |
|---|---|
| 학습 파라미터를 줄이면서 비슷한 성능을 얻는다면 Full Fine-tuning보다 효율적일 것이다. | 파라미터를 99% 줄여도 시간은 7~9%, 메모리는 21~24%만 줄었고, 정확도는 5%p 이상 낮아졌다. |

### 다시, 왜 마지막 Block만 학습했을까?

**Day 8의 Partial Fine-tuning은 비용 대비 균형이 가장 좋은 방식이었다.**

| Full 대비 | 정확도 | 학습 시간 | 메모리 |
|---|---:|---:|---:|
| Partial (Day 8) | −2~4%p | **−27~29%** | **−47~71%** |
| LoRA | −5~6%p | −7~9% | −21~24% |

모델이 작아 Full Fine-tuning의 비용도 충분히 감당할 수 있었고,
비용을 줄이고 싶다면 Adapter보다 학습 범위를 좁히는 쪽이 효과적이었다.

### 기술 선택 기준

| 질문 | 이번 실험 |
|---|---|
| 전체 가중치를 학습할 여유가 있는가? | ✅ Full도 318MB(Basic) |
| 파라미터를 줄이면 성능이 얼마나 떨어지는가? | ❌ LoRA · DoRA는 −5%p 이상 |
| 실제 시간과 메모리가 줄어드는가? | ❌ −7~9% · −21~24% |

**PEFT가 빛나는 상황**

- 모델이 너무 커서 Gradient와 Optimizer State를 메모리에 올릴 수 없을 때
- 작업마다 작은 Adapter만 저장하고 바꿔 끼워야 할 때 (LoRA 22KB vs Full 2MB, Light 기준)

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