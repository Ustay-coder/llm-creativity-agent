import math
import torch
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_distances
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
import asyncio
from dotenv import load_dotenv
from workflow import run_workflow, WorkflowInput

# Load environment variables
load_dotenv()

# 0) 모델 준비
class SemanticEntropyEvaluator:
    def __init__(self, lm_name="gpt2"):
        """
        Semantic Entropy 평가기 초기화
        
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
        
        # 의미 임베딩 모델 로드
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


async def evaluate_answers(user_question):
    """
    workflow를 실행하고 두 답변의 Semantic Entropy를 계산
    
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
    
    # 2. Semantic Entropy Evaluator 초기화
    print("\nSemantic Entropy 평가 시작...")
    print("=" * 80)
    evaluator = SemanticEntropyEvaluator(lm_name="gpt2")
    
    # 3. 각 답변에 대한 Semantic Entropy 계산
    # 원래 질문에 대해 샘플링하여 엔트로피 계산
    print("\n첫 번째 답변의 Semantic Entropy 계산 중...")
    se1, samples1, groups1, probs1 = evaluator.semantic_entropy(
        prompt=user_question,
        num_samples=20,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=128
    )
    
    print(f"첫 번째 답변 Semantic Entropy: {se1:.4f} nats")
    print(f"의미적으로 구분된 클러스터 수: {len(groups1)}")
    
    print("\n두 번째 답변의 Semantic Entropy 계산 중...")
    se2, samples2, groups2, probs2 = evaluator.semantic_entropy(
        prompt=user_question,
        num_samples=20,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=128
    )
    
    print(f"두 번째 답변 Semantic Entropy: {se2:.4f} nats")
    print(f"의미적으로 구분된 클러스터 수: {len(groups2)}")
    
    # 4. 결과 정리
    print("\n" + "=" * 80)
    print("평가 결과 요약")
    print("=" * 80)
    
    evaluation_result = {
        "question": user_question,
        "first_answer": {
            "text": first_answer,
            "semantic_entropy": se1,
            "num_clusters": len(groups1),
            "cluster_probabilities": probs1,
            "samples": samples1,
            "clusters": groups1
        },
        "second_answer": {
            "text": second_answer,
            "semantic_entropy": se2,
            "num_clusters": len(groups2),
            "cluster_probabilities": probs2,
            "samples": samples2,
            "clusters": groups2
        }
    }
    
    # 5. 비교 분석
    print(f"\n질문: {user_question}")
    print(f"\n첫 번째 답변 Semantic Entropy: {se1:.4f} nats ({len(groups1)} 클러스터)")
    print(f"두 번째 답변 Semantic Entropy: {se2:.4f} nats ({len(groups2)} 클러스터)")
    
    if se1 < se2:
        print(f"\n✓ 첫 번째 답변이 더 확실합니다 (낮은 엔트로피)")
        print(f"  엔트로피 차이: {se2 - se1:.4f} nats")
        evaluation_result["winner"] = "first"
    elif se2 < se1:
        print(f"\n✓ 두 번째 답변이 더 확실합니다 (낮은 엔트로피)")
        print(f"  엔트로피 차이: {se1 - se2:.4f} nats")
        evaluation_result["winner"] = "second"
    else:
        print(f"\n= 두 답변의 확실성이 비슷합니다")
        evaluation_result["winner"] = "tie"
    
    # 6. 클러스터 상세 정보 출력
    print("\n" + "=" * 80)
    print("첫 번째 답변 클러스터 상세:")
    print("=" * 80)
    for k, (g, p) in enumerate(zip(groups1, probs1), 1):
        print(f"\n[클러스터 {k}] 확률≈{p:.3f}")
        for idx in g[:3]:  # 각 클러스터에서 최대 3개만 미리보기
            print(f"  - {samples1[idx]}")
        if len(g) > 3:
            print(f"  (+{len(g)-3} 개 더)")
    
    print("\n" + "=" * 80)
    print("두 번째 답변 클러스터 상세:")
    print("=" * 80)
    for k, (g, p) in enumerate(zip(groups2, probs2), 1):
        print(f"\n[클러스터 {k}] 확률≈{p:.3f}")
        for idx in g[:3]:  # 각 클러스터에서 최대 3개만 미리보기
            print(f"  - {samples2[idx]}")
        if len(g) > 3:
            print(f"  (+{len(g)-3} 개 더)")
    
    print("\n" + "=" * 80)
    print("평가 완료!")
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

