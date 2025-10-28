import math
import torch
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer, util
import asyncio
from dotenv import load_dotenv
from workflow import run_workflow, WorkflowInput

# Load environment variables
load_dotenv()

# 0) 모델 준비
class CreativityEvaluator:
    def __init__(self, lm_name="gpt2"):
        """
        창의성 평가기 초기화
        
        평가 지표:
        1. Semantic Entropy: 의미적 불확실성 (Kuhn et al., 2023)
        2. Semantic Distance: 질문-답변 의미 거리 (Beaty & Johnson, 2020)
        3. Novelty: 레퍼런스 대비 신규성
        4. Creativity Score: 정합성 제약을 포함한 창의성 점수
        
        Args:
            lm_name: 사용할 언어 모델 이름 (기본값: gpt2)
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"디바이스: {self.device}")
        
        # 언어 모델 로드
        print(f"언어 모델 로딩 중: {lm_name}")
        self.lm = AutoModelForCausalLM.from_pretrained(lm_name).to(self.device)
        self.tok = AutoTokenizer.from_pretrained(lm_name)
        self.tok.pad_token = self.tok.eos_token
        
        # 의미 임베딩 모델 로드 (SBERT)
        print("임베딩 모델 로딩 중: all-MiniLM-L6-v2")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    def sample_completions(self, prompt, num_samples=16, max_new_tokens=64, 
                          temperature=0.7, top_p=0.95):
        """
        주어진 프롬프트에 대해 N개의 답변 샘플링
        
        Args:
            prompt: 질문 프롬프트
            num_samples: 생성할 샘플 개수
            max_new_tokens: 생성할 최대 토큰 수
            temperature: 샘플링 온도
            top_p: nucleus 샘플링 파라미터
            
        Returns:
            생성된 텍스트 리스트
        """
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.lm.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=num_samples,
                pad_token_id=self.tok.eos_token_id
            )
        texts = [
            self.tok.decode(seq[len(inputs["input_ids"][0]):], skip_special_tokens=True) 
            for seq in out
        ]
        return [t.strip() for t in texts]
    
    def sequence_logprob(self, prompt, completion):
        """
        시퀀스 로그 확률 log p(s|x) 계산
        
        Args:
            prompt: 질문 프롬프트
            completion: 생성된 답변
            
        Returns:
            로그 확률 (값이 클수록 확률이 높음)
        """
        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        enc_full = self.tok(prompt + completion, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            out = self.lm(**enc_full, labels=enc_full["input_ids"])
            avg_loss = out.loss.item()
        
        # 평균 loss는 nats. 값이 클수록(덜 손실) 확률이 큰 셈
        return -avg_loss
    
    def semantic_clusters(self, texts, cosine_threshold=0.3):
        """
        의미 임베딩 기반 계층적 클러스터링
        
        Args:
            texts: 클러스터링할 텍스트 리스트
            cosine_threshold: 코사인 거리 임계값 (낮을수록 엄격)
            
        Returns:
            클러스터 인덱스 리스트의 리스트
        """
        # 임베딩 생성 (정규화됨)
        embs = self.embedder.encode(texts, normalize_embeddings=True)
        
        # 코사인 거리 계산
        D = cosine_distances(embs)
        
        # DBSCAN 클러스터링
        db = DBSCAN(eps=cosine_threshold, min_samples=1, metric="precomputed")
        labels = db.fit_predict(D)
        
        # 클러스터별로 인덱스 그룹화
        clusters = {}
        for idx, lab in enumerate(labels):
            clusters.setdefault(lab, []).append(idx)
        
        return list(clusters.values())
    
    def semantic_entropy(self, prompt, num_samples=16, use_weight=True, 
                        cosine_threshold=0.3, temperature=0.7, top_p=0.95,
                        max_new_tokens=64):
        """
        Semantic Entropy 계산
        
        Args:
            prompt: 질문 프롬프트
            num_samples: 생성할 샘플 개수
            use_weight: 로그우도 가중치 사용 여부
            cosine_threshold: 의미적 동등 판단 임계값
            temperature: 샘플링 온도
            top_p: nucleus 샘플링 파라미터
            max_new_tokens: 생성할 최대 토큰 수
            
        Returns:
            (semantic_entropy, samples, groups, probabilities)
        """
        # 1. 샘플 생성
        samples = self.sample_completions(
            prompt, 
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p
        )
        
        # 2. 샘플별 로그우도 계산
        loglikes = [self.sequence_logprob(prompt, s) for s in samples]
        
        # 3. 의미적 클러스터링
        groups = self.semantic_clusters(samples, cosine_threshold=cosine_threshold)
        
        # 4. 클러스터별 확률 계산
        if use_weight:
            # 가중치: w_i ∝ exp(loglike_i)
            ws = np.exp(np.array(loglikes) - np.max(loglikes))  # 안정화
            Z = ws.sum()
            p_hat = []
            for g in groups:
                p_hat.append(ws[g].sum() / Z)
        else:
            # 단순 빈도
            p_hat = [len(g) / len(samples) for g in groups]
        
        # 5. 엔트로피 계산 (nats)
        p_hat = np.array(p_hat, dtype=float)
        p_hat = p_hat[p_hat > 0]
        se = -np.sum(p_hat * np.log(p_hat))
        
        return se, samples, groups, p_hat.tolist()
    
    def embed_texts(self, texts):
        """
        텍스트를 임베딩 벡터로 변환
        
        Args:
            texts: 문자열 또는 문자열 리스트
            
        Returns:
            정규화된 임베딩 텐서
        """
        return self.embedder.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
    
    def cosine_similarity(self, emb_a, emb_b):
        """
        두 임베딩 간 코사인 유사도 계산
        
        Args:
            emb_a: 첫 번째 임베딩
            emb_b: 두 번째 임베딩
            
        Returns:
            코사인 유사도 (0~1)
        """
        return util.cos_sim(emb_a, emb_b).item()
    
    def semantic_distance(self, question, answer):
        """
        질문-답변 간 의미적 거리 계산 (Beaty & Johnson, 2020)
        
        출처: Automating creativity assessment with SemDis
        https://pmc.ncbi.nlm.nih.gov/articles/PMC8062332/
        
        의미 거리(semantic distance)는 창의성의 핵심 요소입니다.
        질문과 답변이 의미적으로 멀수록 더 창의적인 답변으로 간주됩니다.
        
        Args:
            question: 질문 텍스트
            answer: 답변 텍스트
            
        Returns:
            (distance, similarity) 튜플
            - distance: 의미 거리 (0~2, 높을수록 창의적)
            - similarity: 코사인 유사도 (0~1, 낮을수록 창의적)
        """
        q_emb, a_emb = self.embed_texts([question, answer])
        similarity = self.cosine_similarity(q_emb, a_emb)
        distance = 1.0 - similarity
        return distance, similarity
    
    def novelty_against_reference(self, answer, reference_answers, k=None):
        """
        레퍼런스 답변 집합 대비 신규성 계산
        
        출처: 
        - Beaty & Johnson (2020): Semantic distance 기반 신규성 측정
        - Semantic network analysis for creativity research
        
        레퍼런스 답변들과 비교하여 얼마나 새로운 아이디어인지 측정합니다.
        기존 답변들과 의미적으로 멀수록 신규성이 높습니다.
        
        Args:
            answer: 평가할 답변
            reference_answers: 비교 대상 레퍼런스 답변 리스트
            k: 상위 k개의 먼 답변과의 평균 거리 계산 (기본값: min(5, len(refs)))
            
        Returns:
            (min_distance, knn_avg_distance) 튜플
            - min_distance: 가장 가까운 레퍼런스와의 거리
            - knn_avg_distance: 가장 먼 k개 답변과의 평균 거리 (신규성 강조)
        """
        if not reference_answers:
            return None, None
        
        # 모든 텍스트 임베딩
        all_texts = [answer] + reference_answers
        embs = self.embed_texts(all_texts)
        answer_emb, ref_embs = embs[0], embs[1:]
        
        # 코사인 유사도 계산
        similarities = util.cos_sim(answer_emb, ref_embs).cpu().numpy().flatten()
        distances = 1.0 - similarities
        
        # 최소 거리 (가장 유사한 레퍼런스)
        min_distance = float(np.min(distances))
        
        # k개의 가장 먼 답변과의 평균 거리
        if k is None or k > len(reference_answers):
            k = min(5, len(reference_answers))
        
        topk_distances = np.sort(distances)[-k:]  # 가장 먼 k개
        knn_avg_distance = float(np.mean(topk_distances))
        
        return min_distance, knn_avg_distance
    
    def creativity_score(self, question, answer, alpha=0.35, tau=0.10):
        """
        정합성 제약을 포함한 창의성 점수 계산
        
        출처: Computational creativity evaluation
        https://link.springer.com/article/10.1007/s00146-024-02127-3
        
        창의성은 의미적 거리(novelty)와 정합성(relevance)의 균형입니다.
        - 의미 거리가 클수록 창의적
        - 하지만 질문과 너무 무관하면 안 됨 (정합성 제약)
        
        창의성 점수 = 의미거리 × 정합성_게이트
        
        정합성 게이트는 시그모이드 함수로 구현:
        - similarity > alpha: 정합성 충족, 게이트 ≈ 1
        - similarity < alpha: 정합성 부족, 게이트 ≈ 0 (페널티)
        
        Args:
            question: 질문 텍스트
            answer: 답변 텍스트
            alpha: 정합성 임계값 (기본값: 0.35)
            tau: 시그모이드 기울기 파라미터 (기본값: 0.10)
            
        Returns:
            (score, metadata) 튜플
            - score: 창의성 점수 (0~1)
            - metadata: {'similarity', 'distance', 'gate'} 상세 정보
        """
        distance, similarity = self.semantic_distance(question, answer)
        
        # 소프트 제약 (시그모이드 게이트)
        # gate(sim) = 1 / (1 + exp(-(sim - alpha) / tau))
        gate = 1.0 / (1.0 + math.exp(-(similarity - alpha) / max(tau, 1e-6)))
        
        # 창의성 점수 = 거리 × 게이트
        score = distance * gate
        
        metadata = {
            "similarity": similarity,
            "distance": distance,
            "gate": gate
        }
        
        return score, metadata


async def evaluate_answers(user_question):
    """
    workflow를 실행하고 다중 지표로 두 답변을 종합 평가
    
    평가 지표:
    1. Semantic Entropy: 의미적 불확실성/다양성
    2. Semantic Distance: 질문-답변 의미 거리 (창의성)
    3. Novelty: 두 답변 간 신규성
    4. Creativity Score: 정합성 제약을 고려한 창의성
    
    Args:
        user_question: 사용자 질문
        
    Returns:
        평가 결과 딕셔너리
    """
    # 1. Workflow 실행
    print("=" * 80)
    print("워크플로우 실행 중...")
    print("=" * 80)
    workflow_input = WorkflowInput(input_as_text=user_question)
    result = await run_workflow(workflow_input)
    
    first_answer = result['first_answer']
    second_answer = result['second_answer']
    
    print(f"\n첫 번째 답변 (Composition Agent):\n{first_answer}\n")
    print("-" * 80)
    print(f"\n두 번째 답변 (Truth Agent):\n{second_answer}\n")
    print("=" * 80)
    
    # 2. 창의성 평가기 초기화
    print("\n창의성 평가 시작...")
    print("=" * 80)
    evaluator = CreativityEvaluator(lm_name="gpt2")
    
    # 3. 평가 지표 1: Semantic Entropy
    print("\n" + "=" * 80)
    print("1. Semantic Entropy 계산 (의미적 다양성)")
    print("=" * 80)
    
    print("\n첫 번째 답변의 Semantic Entropy 계산 중...")
    se1, samples1, groups1, probs1 = evaluator.semantic_entropy(
        prompt=user_question,
        num_samples=20,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=128
    )
    
    print(f"→ Semantic Entropy: {se1:.4f} nats")
    print(f"→ 의미 클러스터 수: {len(groups1)}")
    
    print("\n두 번째 답변의 Semantic Entropy 계산 중...")
    se2, samples2, groups2, probs2 = evaluator.semantic_entropy(
        prompt=user_question,
        num_samples=20,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=128
    )
    
    print(f"→ Semantic Entropy: {se2:.4f} nats")
    print(f"→ 의미 클러스터 수: {len(groups2)}")
    
    # 4. 평가 지표 2: Semantic Distance (질문-답변 거리)
    print("\n" + "=" * 80)
    print("2. Semantic Distance 계산 (질문-답변 의미 거리)")
    print("=" * 80)
    
    print("\n첫 번째 답변...")
    dist1, sim1 = evaluator.semantic_distance(user_question, first_answer)
    print(f"→ 의미 거리: {dist1:.4f} (높을수록 창의적)")
    print(f"→ 유사도: {sim1:.4f}")
    
    print("\n두 번째 답변...")
    dist2, sim2 = evaluator.semantic_distance(user_question, second_answer)
    print(f"→ 의미 거리: {dist2:.4f} (높을수록 창의적)")
    print(f"→ 유사도: {sim2:.4f}")
    
    # 5. 평가 지표 3: Novelty (상호 간 신규성)
    print("\n" + "=" * 80)
    print("3. Novelty 계산 (상호 신규성)")
    print("=" * 80)
    
    print("\n첫 번째 답변의 두 번째 답변 대비 신규성...")
    min_dist_1vs2, knn_dist_1vs2 = evaluator.novelty_against_reference(
        first_answer, [second_answer], k=1
    )
    print(f"→ 최소 거리: {min_dist_1vs2:.4f}")
    print(f"→ 평균 거리: {knn_dist_1vs2:.4f}")
    
    print("\n두 번째 답변의 첫 번째 답변 대비 신규성...")
    min_dist_2vs1, knn_dist_2vs1 = evaluator.novelty_against_reference(
        second_answer, [first_answer], k=1
    )
    print(f"→ 최소 거리: {min_dist_2vs1:.4f}")
    print(f"→ 평균 거리: {knn_dist_2vs1:.4f}")
    
    # 6. 평가 지표 4: Creativity Score
    print("\n" + "=" * 80)
    print("4. Creativity Score 계산 (정합성 제약 포함)")
    print("=" * 80)
    
    print("\n첫 번째 답변...")
    cs1, meta1 = evaluator.creativity_score(user_question, first_answer)
    print(f"→ 창의성 점수: {cs1:.4f}")
    print(f"→ 정합성 게이트: {meta1['gate']:.4f}")
    
    print("\n두 번째 답변...")
    cs2, meta2 = evaluator.creativity_score(user_question, second_answer)
    print(f"→ 창의성 점수: {cs2:.4f}")
    print(f"→ 정합성 게이트: {meta2['gate']:.4f}")
    
    # 7. 종합 결과 정리
    print("\n" + "=" * 80)
    print("📊 종합 평가 결과")
    print("=" * 80)
    
    evaluation_result = {
        "question": user_question,
        "first_answer": {
            "text": first_answer,
            "semantic_entropy": se1,
            "num_clusters": len(groups1),
            "cluster_probabilities": probs1,
            "samples": samples1,
            "clusters": groups1,
            "semantic_distance": dist1,
            "similarity": sim1,
            "novelty_vs_other": knn_dist_1vs2,
            "creativity_score": cs1,
            "creativity_metadata": meta1
        },
        "second_answer": {
            "text": second_answer,
            "semantic_entropy": se2,
            "num_clusters": len(groups2),
            "cluster_probabilities": probs2,
            "samples": samples2,
            "clusters": groups2,
            "semantic_distance": dist2,
            "similarity": sim2,
            "novelty_vs_other": knn_dist_2vs1,
            "creativity_score": cs2,
            "creativity_metadata": meta2
        }
    }
    
    # 8. 비교 분석
    print(f"\n질문: {user_question}\n")
    
    print("┌─────────────────────────────────────────────────────────────┐")
    print("│  지표별 비교                                                │")
    print("├─────────────────────────────────────────────────────────────┤")
    
    # Semantic Entropy 비교
    print(f"│  1. Semantic Entropy (낮을수록 확실, 높을수록 다양)         │")
    print(f"│     First:  {se1:6.4f} nats ({len(groups1)} 클러스터)")
    print(f"│     Second: {se2:6.4f} nats ({len(groups2)} 클러스터)")
    if se1 < se2:
        print(f"│     → First가 더 확실함 (차이: {se2-se1:.4f})")
    elif se2 < se1:
        print(f"│     → Second가 더 확실함 (차이: {se1-se2:.4f})")
    else:
        print(f"│     → 비슷함")
    print("│")
    
    # Semantic Distance 비교
    print(f"│  2. Semantic Distance (높을수록 창의적)                     │")
    print(f"│     First:  {dist1:6.4f}")
    print(f"│     Second: {dist2:6.4f}")
    if dist1 > dist2:
        print(f"│     → First가 더 창의적 (차이: {dist1-dist2:.4f})")
    elif dist2 > dist1:
        print(f"│     → Second가 더 창의적 (차이: {dist2-dist1:.4f})")
    else:
        print(f"│     → 비슷함")
    print("│")
    
    # Novelty 비교
    print(f"│  3. Novelty (상호 신규성, 높을수록 독창적)                 │")
    print(f"│     First vs Second:  {knn_dist_1vs2:6.4f}")
    print(f"│     Second vs First:  {knn_dist_2vs1:6.4f}")
    print("│")
    
    # Creativity Score 비교
    print(f"│  4. Creativity Score (정합성 제약 포함, 높을수록 창의적)    │")
    print(f"│     First:  {cs1:6.4f} (게이트: {meta1['gate']:.4f})")
    print(f"│     Second: {cs2:6.4f} (게이트: {meta2['gate']:.4f})")
    if cs1 > cs2:
        print(f"│     → First가 더 창의적 (차이: {cs1-cs2:.4f})")
    elif cs2 > cs1:
        print(f"│     → Second가 더 창의적 (차이: {cs2-cs1:.4f})")
    else:
        print(f"│     → 비슷함")
    print("└─────────────────────────────────────────────────────────────┘")
    
    # 9. 종합 판정
    print("\n" + "=" * 80)
    print("🏆 종합 판정")
    print("=" * 80)
    
    scores_first = {
        "entropy_better": se1 < se2,  # 낮을수록 좋음
        "distance_better": dist1 > dist2,  # 높을수록 좋음
        "creativity_better": cs1 > cs2  # 높을수록 좋음
    }
    
    scores_second = {
        "entropy_better": se2 < se1,
        "distance_better": dist2 > dist1,
        "creativity_better": cs2 > cs1
    }
    
    first_wins = sum(scores_first.values())
    second_wins = sum(scores_second.values())
    
    print(f"\n첫 번째 답변 (Composition Agent) 승점: {first_wins}/3")
    print(f"두 번째 답변 (Truth Agent) 승점: {second_wins}/3")
    
    if first_wins > second_wins:
        print(f"\n✓ 첫 번째 답변(Composition Agent)이 전반적으로 더 우수합니다")
        evaluation_result["overall_winner"] = "first"
    elif second_wins > first_wins:
        print(f"\n✓ 두 번째 답변(Truth Agent)이 전반적으로 더 우수합니다")
        evaluation_result["overall_winner"] = "second"
    else:
        print(f"\n= 두 답변이 전반적으로 비슷한 수준입니다")
        evaluation_result["overall_winner"] = "tie"
    
    # 해석
    print("\n💡 해석:")
    if se1 > se2:
        print(f"  - First는 더 다양한 답변을 생성 (SE: {se1:.3f} vs {se2:.3f})")
    if dist1 > dist2:
        print(f"  - First는 질문과 더 먼 거리 (창의성 높음: {dist1:.3f} vs {dist2:.3f})")
    if cs1 > cs2:
        print(f"  - First는 정합성을 유지하면서 창의적 (CS: {cs1:.3f} vs {cs2:.3f})")
    
    # 10. 클러스터 상세 정보 출력 (선택적)
    print("\n" + "=" * 80)
    print("📋 Semantic Entropy 클러스터 상세")
    print("=" * 80)
    
    print("\n[첫 번째 답변 클러스터]")
    for k, (g, p) in enumerate(zip(groups1, probs1), 1):
        print(f"\n  클러스터 {k} (확률: {p:.3f})")
        for idx in g[:3]:  # 각 클러스터에서 최대 3개만 미리보기
            print(f"    - {samples1[idx]}")
        if len(g) > 3:
            print(f"    (+{len(g)-3} 개 더)")
    
    print("\n[두 번째 답변 클러스터]")
    for k, (g, p) in enumerate(zip(groups2, probs2), 1):
        print(f"\n  클러스터 {k} (확률: {p:.3f})")
        for idx in g[:3]:  # 각 클러스터에서 최대 3개만 미리보기
            print(f"    - {samples2[idx]}")
        if len(g) > 3:
            print(f"    (+{len(g)-3} 개 더)")
    
    print("\n" + "=" * 80)
    print("✅ 평가 완료!")
    print("=" * 80)
    
    return evaluation_result


async def main():
    """메인 함수"""
    # 사용자 질문 입력받기
    user_question = input("질문을 입력하세요: ")
    
    # 평가 실행
    result = await evaluate_answers(user_question)
    
    return result


if __name__ == "__main__":
    # asyncio를 사용하여 async main 함수 실행
    asyncio.run(main())

