# LLM Creativity Agent

LLM 에이전트의 답변 품질을 다차원적으로 평가하는 시스템입니다.

## 평가 지표

본 시스템은 4가지 주요 지표로 답변의 창의성을 측정합니다:

1. **Semantic Entropy** - 의미적 다양성/불확실성
2. **Semantic Distance** - 질문-답변 간 의미 거리 (창의성)
3. **Novelty** - 답변 간 신규성
4. **Creativity Score** - 정합성 제약을 고려한 종합 창의성

## 프로젝트 구조

- `workflow.py`: Truth Agent, Liar Agent, Composition Agent를 포함한 워크플로우
- `run.py`: 워크플로우 실행 스크립트
- `evaluate.py`: 다중 지표 기반 답변 평가 시스템

## 설치 방법

```bash
# 가상환경 활성화
source venv/bin/activate

# 필요한 패키지 설치
pip install -r requirements.txt
```

## 사용 방법

### 1. 워크플로우 실행
```bash
python run.py
```

### 2. 답변 평가
```bash
python evaluate.py
```

---

## Semantic Entropy를 사용한 답변 평가

### 📚 이론적 배경

이 프로젝트의 평가 방법론은 다음 논문을 기반으로 합니다:

> **Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation**  
> Lorenz Kuhn, Yarin Gal, Sebastian Farquhar  
> OATML Group, Department of Computer Science, University of Oxford  
> arXiv:2302.09664 (2023)  
> 📄 [논문 링크](https://arxiv.org/pdf/2302.09664)

### 🎯 핵심 개념

#### 1. 문제: 왜 기존 엔트로피 측정은 불충분한가?

전통적인 예측 엔트로피(Predictive Entropy)는 **토큰 수준의 불확실성**만 측정합니다. 하지만 자연어에서는 **의미적으로 동일한 답변**이 다양한 형태로 표현될 수 있습니다:

- "프랑스의 수도는 파리입니다" ≈ "파리는 프랑스의 수도입니다"
- "Thomas Edison" ≈ "Edison" ≈ "에디슨"

모델이 위의 두 문장 사이에서 불확실하다면, 이는 **형태(lexical form)**에 대한 불확실성일 뿐, **의미(semantic content)**에 대한 불확실성은 아닙니다.

#### 2. 해결책: Semantic Entropy

**Semantic Entropy**는 의미적으로 동등한 답변들을 하나로 묶어, **의미 수준의 불확실성**을 측정합니다.

### 📐 계산 방식

#### Step 1: 다중 샘플 생성

주어진 질문 `x`에 대해, 모델로부터 `N`개의 답변을 샘플링합니다:

```
s₁, s₂, ..., sₙ ~ p(s|x)
```

**예시:**
```
질문: "미국의 3대 대통령은 누구인가?"

샘플들:
s₁ = "Thomas Jefferson"
s₂ = "Jefferson"  
s₃ = "Thomas Jefferson"
s₄ = "James Madison"
s₅ = "토마스 제퍼슨"
...
```

#### Step 2: 시퀀스 로그 확률 계산

각 샘플 `sᵢ`에 대한 로그 확률 `log p(sᵢ|x)`를 계산합니다:

```python
def sequence_logprob(prompt, completion):
    # prompt + completion의 손실(loss) 계산
    loss = model(prompt + completion).loss
    return -loss  # 낮은 loss = 높은 확률
```

#### Step 3: 의미적 클러스터링

**핵심 아이디어:** 두 문장이 서로를 함의(entailment)할 수 있다면, 같은 의미를 갖습니다.

1. **임베딩 생성:** 각 샘플을 의미 벡터로 변환
   ```python
   embeddings = SentenceTransformer.encode(samples)
   ```

2. **코사인 거리 계산:** 샘플 간 의미적 유사도 측정
   ```python
   D = cosine_distances(embeddings)
   ```

3. **DBSCAN 클러스터링:** 의미적으로 유사한 샘플들을 그룹화
   ```python
   clusters = DBSCAN(eps=threshold, metric="precomputed").fit(D)
   ```

**예시 클러스터링 결과:**
```
클러스터 1 (Thomas Jefferson):
  - "Thomas Jefferson"
  - "Jefferson"
  - "토마스 제퍼슨"

클러스터 2 (James Madison):
  - "James Madison"
  - "Madison"
```

#### Step 4: 의미별 확률 계산

각 의미 클러스터 `mⱼ`에 속한 샘플들의 확률을 합산합니다:

**가중치 방식 (논문 권장):**

```
p(mⱼ|x) = Σᵢ∈Cⱼ exp(log p(sᵢ|x)) / Z

여기서:
- Cⱼ: 클러스터 j에 속한 샘플 인덱스들
- Z: 정규화 상수 (모든 샘플 확률의 합)
```

**단순 빈도 방식:**

```
p(mⱼ|x) = |Cⱼ| / N

여기서:
- |Cⱼ|: 클러스터 j의 샘플 개수
- N: 전체 샘플 개수
```

**예시:**
```
p(Thomas Jefferson) = 0.70
p(James Madison) = 0.30
```

#### Step 5: Semantic Entropy 계산

의미 분포에 대한 엔트로피를 계산합니다:

```
SE(x) = -Σⱼ p(mⱼ|x) log p(mⱼ|x)
```

**예시 계산:**
```
SE = -(0.70 × log(0.70) + 0.30 × log(0.30))
   = -(0.70 × (-0.357) + 0.30 × (-1.204))
   = -(-0.250 + -0.361)
   = 0.611 nats
```

### 📊 해석

- **낮은 Semantic Entropy (0에 가까움)**
  - 대부분의 샘플이 동일한 의미로 수렴
  - 모델이 답변에 대해 **확신함**
  - 예: 모든 샘플이 "파리"라는 답변으로 수렴

- **높은 Semantic Entropy (log(클러스터 수)에 가까움)**
  - 샘플들이 여러 다른 의미로 분산
  - 모델이 답변에 대해 **불확실함**
  - 예: "파리", "런던", "베를린" 등 다양한 답변

### 🔑 핵심 인사이트: 의미 수준 vs 토큰 수준

#### 왜 Semantic Entropy인가?

논문의 핵심 기여는 **토큰 시퀀스 수준이 아닌, 의미(meaning) 수준의 확률분포 엔트로피**를 측정한다는 점입니다.

**전통적인 엔트로피의 문제:**

```
질문: "프랑스의 수도는?"

모델 샘플들:
- "파리입니다"
- "Paris입니다"  
- "파리예요"
- "Paris예요"
- "수도는 파리입니다"
```

- **토큰 수준 엔트로피:** 5개의 다른 시퀀스 → 높은 엔트로피 → "불확실하다"로 오판
- **의미 수준 엔트로피:** 모두 "파리"라는 하나의 의미 → 낮은 엔트로피 → "확신한다" ✅

#### "같은 의미, 다른 표현" 문제 해결

Semantic Entropy는 **표현의 다양성(lexical diversity)**과 **의미의 다양성(semantic diversity)**을 구분합니다:

| 상황 | 토큰 엔트로피 | 의미 엔트로피 | 해석 |
|------|--------------|--------------|------|
| "파리", "Paris", "파리예요" | 높음 ❌ | **낮음** ✅ | 확신함 |
| "파리", "런던", "베를린" | 높음 ✅ | **높음** ✅ | 불확실함 |
| "파리", "파리", "파리" | 낮음 ✅ | **낮음** ✅ | 확신함 |

**핵심 원리:**
> 같은 의미인데 다른 표현을 같은 의미 클래스(semantic cluster)에 묶음으로써,  
> 표현 다양성으로 인한 **불필요한 엔트로피 증가를 방지**합니다.

#### 모델의 답변 다양성 측정

Semantic Entropy를 통해 **어떤 모델이 더 다양한 의미의 답변을 생성하는지** 측정할 수 있습니다:

**시나리오 A: 보수적 모델 (낮은 SE)**
```
질문: "창의적인 이야기를 만들어줘"

답변 샘플들:
클러스터 1 (90%): "옛날 옛날에 공주가 살았어요" (의미적으로 유사)
  - "옛날에 공주가 살았습니다"
  - "예전에 한 공주가 있었어요"
  - "옛날 옛날 한 왕국에 공주가 살았습니다"
  
클러스터 2 (10%): "어느 날 소년이 모험을 떠났어요"

→ SE ≈ 0.47 nats (낮음)
→ 해석: 모델이 특정 답변에 집중, 창의성 부족
```

**시나리오 B: 창의적 모델 (높은 SE)**
```
질문: "창의적인 이야기를 만들어줘"

답변 샘플들:
클러스터 1 (25%): "옛날 옛날에 공주가 살았어요"
클러스터 2 (20%): "우주 탐험가가 외계 행성을 발견했어요"
클러스터 3 (20%): "로봇과 인간이 친구가 되었어요"
클러스터 4 (20%): "마법사가 시간을 거슬렀어요"
클러스터 5 (15%): "음악이 세상을 구했어요"

→ SE ≈ 1.56 nats (높음)
→ 해석: 모델이 다양한 의미의 답변 생성, 창의성 풍부
```

#### 우리 프로젝트에서의 적용

**Truth Agent vs Composition Agent 비교:**

```python
# Truth Agent 평가
SE(Truth Agent) = 0.3 nats  
→ 사실 기반 답변, 의미적으로 일관됨, 다양성 낮음

# Composition Agent 평가  
SE(Composition Agent) = 1.2 nats
→ Truth + Liar 조합, 의미적으로 다양함, 창의성 높음
```

**해석:**
- **낮은 SE (Truth Agent):** 현실 세계 사실에 기반한 일관된 답변
- **높은 SE (Composition Agent):** 진실과 거짓을 조합하여 다양한 창의적 답변 생성

> 💡 **중요:** SE가 높다고 항상 나쁜 것은 아닙니다!  
> - 사실 기반 QA: 낮은 SE가 좋음 (확신 필요)  
> - 창의적 생성: 높은 SE가 좋을 수 있음 (다양성 필요)

### 🔬 `evaluate.py` 구현 상세

```python
class SemanticEntropyEvaluator:
    def semantic_entropy(
        self, 
        prompt,              # 질문
        num_samples=16,      # 생성할 샘플 개수
        use_weight=True,     # 로그우도 가중치 사용
        cosine_threshold=0.3, # 클러스터링 임계값
        temperature=0.7,     # 샘플링 다양성
        top_p=0.95          # Nucleus 샘플링
    ):
        # 1. N개 답변 샘플링
        samples = self.sample_completions(prompt, num_samples)
        
        # 2. 각 샘플의 로그 확률 계산
        loglikes = [self.sequence_logprob(prompt, s) for s in samples]
        
        # 3. 의미적 클러스터링
        groups = self.semantic_clusters(samples, cosine_threshold)
        
        # 4. 클러스터별 확률 계산
        if use_weight:
            ws = np.exp(loglikes - np.max(loglikes))
            p_hat = [ws[g].sum() / ws.sum() for g in groups]
        else:
            p_hat = [len(g) / len(samples) for g in groups]
        
        # 5. 엔트로피 계산
        p_hat = np.array(p_hat)[p_hat > 0]
        semantic_entropy = -np.sum(p_hat * np.log(p_hat))
        
        return semantic_entropy
```

### 📈 실험적 검증 (논문 결과)

논문에서는 TriviaQA와 CoQA 데이터셋에서 Semantic Entropy가 다음보다 우수한 성능을 보였습니다:

| 방법 | AUROC (TriviaQA) | 설명 |
|------|------------------|------|
| **Semantic Entropy** | **0.828** | 제안된 방법 |
| Normalized Entropy | 0.802 | 길이 정규화 엔트로피 |
| Lexical Similarity | 0.785 | ROUGE-L 기반 |
| p(True) | 0.750 | 자가평가 방식 |

### 🎯 우리 프로젝트에서의 활용

`evaluate.py`는 두 개의 에이전트 답변을 비교합니다:

1. **Composition Agent** (Truth + Liar 답변 조합)
2. **Truth Agent** (사실 기반 답변)

각 답변에 대해 Semantic Entropy를 계산하여:
- **낮은 SE → 확신 있는 답변** (신뢰도 높음)
- **높은 SE → 불확실한 답변** (신뢰도 낮음)

### 💡 주요 하이퍼파라미터

| 파라미터 | 기본값 | 설명 | 영향 |
|---------|--------|------|------|
| `num_samples` | 20 | 생성할 샘플 개수 | 많을수록 정확하지만 느림 |
| `cosine_threshold` | 0.25 | 의미 동등성 임계값 | 낮을수록 엄격한 클러스터링 |
| `temperature` | 0.7 | 샘플링 다양성 | 높을수록 다양한 답변 생성 |
| `use_weight` | True | 확률 가중치 사용 | 더 정확한 확률 추정 |

---

## 추가 평가 지표

Semantic Entropy 외에도 창의성을 다각도로 측정하기 위한 추가 지표들을 구현했습니다.

### 📏 2. Semantic Distance (의미 거리)

#### 이론적 배경

> **Automating creativity assessment with SemDis: An open platform for computing semantic distance**  
> Roger E. Beaty, Dan R. Johnson (2020)  
> Behavior Research Methods  
> 📄 [논문 링크](https://pmc.ncbi.nlm.nih.gov/articles/PMC8062332/)

**핵심 개념:**
- 창의적 사고는 기존 개념에서 멀리 떨어진 아이디어를 생성하는 능력
- 질문과 답변 간의 의미적 거리가 클수록 더 창의적인 답변

#### 계산 방식

```python
# 1. 질문과 답변을 SBERT로 임베딩
q_emb = embedder.encode(question)
a_emb = embedder.encode(answer)

# 2. 코사인 유사도 계산
similarity = cosine_similarity(q_emb, a_emb)

# 3. 의미 거리 = 1 - 유사도
distance = 1.0 - similarity
```

**해석:**
- **거리 0.0~0.3**: 질문과 매우 유사 (안전한 답변)
- **거리 0.3~0.6**: 적당한 거리 (균형잡힌 답변)
- **거리 0.6~1.0**: 질문과 먼 거리 (창의적 답변)

**예시:**

| 질문 | 답변 | 거리 | 해석 |
|------|------|------|------|
| "벽돌의 용도는?" | "집을 짓는다" | 0.15 | 전형적 답변 |
| "벽돌의 용도는?" | "문진으로 쓴다" | 0.45 | 창의적 답변 |
| "벽돌의 용도는?" | "악기로 만든다" | 0.72 | 매우 창의적 |

---

### 🆕 3. Novelty (신규성)

#### 이론적 배경

신규성(Novelty)은 기존 아이디어들과 얼마나 다른지를 측정합니다. 레퍼런스 답변 집합과의 의미적 거리를 계산하여 독창성을 평가합니다.

**측정 방식:**

1. **최소 거리 (Min Distance)**
   - 가장 유사한 레퍼런스와의 거리
   - 기존 아이디어와 얼마나 다른지

2. **k-NN 평균 거리**
   - 가장 먼 k개 답변과의 평균 거리
   - 전반적인 독창성 강조

#### 계산 방식

```python
# 1. 답변과 모든 레퍼런스 임베딩
answer_emb = embedder.encode(answer)
ref_embs = embedder.encode(reference_answers)

# 2. 코사인 유사도 → 거리 변환
similarities = cosine_similarity(answer_emb, ref_embs)
distances = 1.0 - similarities

# 3. 신규성 지표 계산
min_distance = min(distances)  # 가장 유사한 것과의 거리
knn_distance = mean(top_k_distances)  # 상위 k개 평균
```

**해석:**
- **높은 신규성**: 기존 답변들과 매우 다름 (독창적)
- **낮은 신규성**: 기존 답변들과 유사함 (평범함)

**우리 프로젝트에서의 활용:**
- First Answer의 Second Answer 대비 신규성
- Second Answer의 First Answer 대비 신규성
- 두 에이전트가 얼마나 다른 관점을 제시하는지 측정

---

### 🎨 4. Creativity Score (창의성 점수)

#### 이론적 배경

> **Computational creativity evaluation**  
> AI and Ethics (2024)  
> 📄 [논문 링크](https://link.springer.com/article/10.1007/s00146-024-02127-3)

**핵심 통찰:**
창의성은 **신규성(Novelty)**과 **정합성(Relevance)**의 균형입니다.
- 너무 동떨어진 답변은 무의미함
- 적절한 정합성을 유지하면서 새로워야 함

#### 계산 방식

```python
# 1. 의미 거리 계산
distance = semantic_distance(question, answer)

# 2. 정합성 게이트 (Sigmoid)
# similarity > alpha일 때 통과, 아니면 페널티
gate = 1 / (1 + exp(-(similarity - alpha) / tau))

# 3. 창의성 점수 = 거리 × 게이트
creativity_score = distance * gate
```

**파라미터:**
- `alpha = 0.35`: 정합성 임계값 (최소 유사도)
- `tau = 0.10`: 시그모이드 기울기

**시각화:**

```
게이트 함수:
1.0 ┤        ╭────────
    │       ╱
0.5 ┤      ╱  
    │     ╱
0.0 ┤────╯
    └────┬────┬────┬──> similarity
       0.2  0.35 0.5
           (alpha)
```

**예시:**

| 질문 | 답변 | 거리 | 유사도 | 게이트 | 점수 | 해석 |
|------|------|------|--------|--------|------|------|
| "태양광 효율 향상?" | "패널 청소하기" | 0.3 | 0.7 | 1.0 | 0.30 | 정합적이나 평범 |
| "태양광 효율 향상?" | "나노 코팅 적용" | 0.6 | 0.4 | 0.92 | 0.55 | 창의적이고 정합적 ✅ |
| "태양광 효율 향상?" | "우주 정거장 건설" | 0.9 | 0.1 | 0.02 | 0.02 | 창의적이나 무관함 |

**해석:**
- **높은 점수**: 창의적이면서 정합적인 답변
- **중간 점수**: 적절히 균형잡힌 답변
- **낮은 점수**: 너무 평범하거나 무관한 답변

---

## 📊 종합 평가 방식

`evaluate.py`는 4가지 지표를 모두 계산하여 종합 평가합니다:

```python
evaluator = CreativityEvaluator()

# 1. Semantic Entropy (의미적 다양성)
se, samples, groups, probs = evaluator.semantic_entropy(question)

# 2. Semantic Distance (창의성)
distance, similarity = evaluator.semantic_distance(question, answer)

# 3. Novelty (독창성)
min_dist, knn_dist = evaluator.novelty_against_reference(answer, refs)

# 4. Creativity Score (종합 창의성)
score, metadata = evaluator.creativity_score(question, answer)
```

### 평가 결과 예시

```
┌─────────────────────────────────────────────────────────────┐
│  지표별 비교                                                │
├─────────────────────────────────────────────────────────────┤
│  1. Semantic Entropy (낮을수록 확실, 높을수록 다양)         │
│     First:  1.2340 nats (5 클러스터)                        │
│     Second: 0.4567 nats (2 클러스터)                        │
│     → Second가 더 확실함 (차이: 0.7773)                     │
│                                                             │
│  2. Semantic Distance (높을수록 창의적)                     │
│     First:  0.6234                                          │
│     Second: 0.3456                                          │
│     → First가 더 창의적 (차이: 0.2778)                      │
│                                                             │
│  3. Novelty (상호 신규성, 높을수록 독창적)                 │
│     First vs Second:  0.5678                                │
│     Second vs First:  0.5678                                │
│                                                             │
│  4. Creativity Score (정합성 제약 포함, 높을수록 창의적)    │
│     First:  0.5789 (게이트: 0.9234)                         │
│     Second: 0.3123 (게이트: 0.9012)                         │
│     → First가 더 창의적 (차이: 0.2666)                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 📖 참고문헌

### 1. Semantic Entropy
```bibtex
@article{kuhn2023semantic,
  title={Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation},
  author={Kuhn, Lorenz and Gal, Yarin and Farquhar, Sebastian},
  journal={arXiv preprint arXiv:2302.09664},
  year={2023}
}
```

### 2. Semantic Distance
```bibtex
@article{beaty2020automating,
  title={Automating creativity assessment with SemDis: An open platform for computing semantic distance},
  author={Beaty, Roger E and Johnson, Dan R},
  journal={Behavior Research Methods},
  volume={53},
  pages={757--780},
  year={2021},
  publisher={Springer}
}
```

### 3. Creativity Score
```bibtex
@article{creativity2024computational,
  title={Computational creativity evaluation},
  journal={AI and Ethics},
  year={2024},
  publisher={Springer}
}
```

---

## 🔗 추가 자료

- [Semantic Entropy 논문](https://arxiv.org/pdf/2302.09664)
- [SemDis 논문 (Semantic Distance)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8062332/)
- [Creativity Score 논문](https://link.springer.com/article/10.1007/s00146-024-02127-3)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Sentence Transformers](https://www.sbert.net/)

---

## 라이센스

MIT License


## 변동 사항 (10.28)
1. test_dataset.csv 에 창의성을 평가할 수 있는 10개의 질문을 출처와 함께 저장. (10.28, 10.00)
2. 모델의 속도, temperature 조절을 위해 gpt-5 -> gpt-4o-mini 로 조절 (10.28, 10.00)
3. Truth model, Liar 모델에 다음과 같은 프롬프트를 추가함 (10.28, 14:15)
- "다음 질문에 대한 가능한 해법을 3가지 생각해보고, 각각 간단히 설명하세요" -> 연쇄적 사고(Chain-of-Thought) 유도
- "각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요" -> 비평자 역할(자기-비판 모드)을 수행하며, 논리적 일관성과 현실성을 따져 최종안을 결정 -> 신선하면서도 정당화 가능한 답변 도출
4. Truth model, Liar Model, Composition 모델에 각각의 역할을 부여하기 위해 다음과 같은 프롬프트를 추가함 (10.28, 14.47)
- Liar 에 "당신은 틀에 박히지 않은 기발한 해결책 제시자입니다." 프롬프트 추가 -> 역할 부여
- Truth 에 "보수적이고 검증된 방법 옹호자" 프롬프트 추가 -> 역할 부여
- Composition에 "당신은 다양한 관점을 하나로 종합하는 판정자입니다. 두 의견을 종합해 최적의 답변을 작성하세요." 프롬프트 추가 -> 역할 부여
- Composition에 "다음 답변에 대한 가능한 조합들을 3가지 생각해보고, 각각 간단히 설명하세요. 각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요" 프롬프트 추가 -> 논리적 일관성 유지.
5. rag에 대한 모델 정의는 제거함 (10.28, 14.52)
- 본 연구의 주제와 벗어난 내용이기 때문임.

[10.28 15:00 진행상황]
환각형 답변의 품질 편차: 어떤 환각 유도 프롬프트에서는 질문과 완전히 동떨어진 비현실적 답변이 나와버리기도 합니다. 이 경우 결합 모델이 이를 활용하지 못하고 사실상 현실형 답변에 의존하게 되므로 창의성 향상이 제한됩니다. 반대로 환각 답변이 질문 맥락을 유지한 채 참신한 정보를 제시하면 결합 답변의 창의성이 올라갈 수 있습니다.

결합 전략의 한계: 두 답변을 단순 나열하거나 절충하는 방식만으로는 시너지를 내기 어렵습니다. 결합 LLM이 충분히 두 답변의 장점을 살려 통합하지 못하면, 최종 답변은 여전히 한쪽 답변과 유사하게 평범하거나 무관하게 흐를 수 있습니다. 결합 과정 자체에 보다 능동적인 창의성이 필요할 수 있습니다 (예: 단순한 병합이 아니라, 아이디어를 재구성하거나 재해석하는 기능).

평가 샘플의 한계: 질문이 10개로 적고 유형이 제한적이어서, 특정 질문에서는 환각의 효과가 두드러지지만 다른 질문에서는 그렇지 않을 수 있습니다. 예컨대, 사실 중심의 질문(정확한 답변이 정해진 경우)에서는 환각을 가미하는 것이 오히려 혼란만 주고 창의점수가 떨어졌을 가능성이 있습니다. 반면 개방형 문제(여러 해법이 가능한 경우)에서는 환각이 새로운 해결책을 제시하여 창의성을 높였을 것입니다.

=> 
## To Do (10.28) 
- 1. Composotion 모델에서 능동적으로 아이디어를 재구성할 수 있도록 프롬프트 개선 필요
- 2. 환각 답변이 질문 맥락을 유지할 수 있도록 프롬프트 개선 필요

[10.28 15:33 진행상황]
1. 모델 프롬프트, 아키텍쳐를 수정함

- Liar model이 다음 프롬프트와 함께 첫 대답을 생성 : 
당신은 틀에 박히지 않은 기발한 해결책 제시자입니다. 당신은 현실 세계에서 일어나지 않은 일들을 기준으로 질문자가 물어본 내용에 대답해야 합니다.
-----
user_question :  {{state.user_question}}

다음 질문에 대한 가능한 해법을 3가지 생각해보고, 각각 간단히 설명하세요. 각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요
-----

- Truth model이 다음 프롬프트와 함께 Liar model의 비판적 관점을 제시

당신은 보수적이고 검증된 방법 옹호자입니다. 당신은 현실 세계에서 일어나는 일들을 기준으로 몽상가가 제시한 관점에 대한 비판적 시각을 제시해야 합니다. 
-----
user_question :  {{state.user_question}}
liar_answer :  {{state.liar_value}}

제시된 관점에 대한 비판적 관점을 3가지 생각해보고, 각각 간단히 설명하세요. 각 관점의 장단점을 검토한 뒤 최종 답을 도출하세요
-----

- Composition model이 비판적 관점과 새로운 관점을 능동적으로 조합
당신은 다양한 관점을 하나로 종합하는 판정자입니다. 두 의견을 종합해 최적의 답변을 작성하세요.

User question =  {{state.user_question}}.
New idea =  {{state.liar_value}} 
Critic view = {{state.truthvalue}}

새로운 관점과 비판적 관점들을 조정하여 가능한 조합들을 3가지 생각해보고, 각각 간단히 설명하세요. 각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요




