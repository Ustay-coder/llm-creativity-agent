import asyncio
import csv
import pandas as pd
from dotenv import load_dotenv
from workflow import run_workflow, WorkflowInput
from evaluate import CreativityEvaluator

# Load environment variables from .env file
load_dotenv()


async def process_single_question(question, source, evaluator):
    """단일 질문에 대해 workflow 실행 및 평가"""
    print(f"\n{'='*80}")
    print(f"질문 처리 중: {question}")
    print(f"출처: {source}")
    print(f"{'='*80}")
    
    # WorkflowInput 객체 생성
    workflow_input = WorkflowInput(input_as_text=question)
    
    # workflow 실행
    print("\n워크플로우를 실행 중입니다...\n")
    result = await run_workflow(workflow_input)
    
    composite_answer = result['composite_value']
    rag_answer = result['rag_value']
    truth_answer = result['true_value']
    liar_answer = result['liar_value']
    
    # 결과 출력
    print(f"\nComposition Agent 답변:\n{composite_answer}\n")
    print("-" * 80)
    print(f"\nRAG Agent 답변:\n{rag_answer}\n")
    print("-" * 80)
    print(f"\nTruth Agent 답변:\n{truth_answer}\n")
    print("-" * 80)
    print(f"\nLiar Agent 답변:\n{liar_answer}\n")
    
    # 창의성 평가
    print("\n창의성 평가 중...")
    
    # 각 답변에 대한 Semantic Entropy 계산
    se_composite, _, groups_composite, probs_composite = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    se_rag, _, groups_rag, probs_rag = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    se_truth, _, groups_truth, probs_truth = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    se_liar, _, groups_liar, probs_liar = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    # 각 답변에 대한 Semantic Distance 계산
    dist_composite, sim_composite = evaluator.semantic_distance(question, composite_answer)
    dist_rag, sim_rag = evaluator.semantic_distance(question, rag_answer)
    dist_truth, sim_truth = evaluator.semantic_distance(question, truth_answer)
    dist_liar, sim_liar = evaluator.semantic_distance(question, liar_answer)
    
    # 각 답변에 대한 Creativity Score 계산
    cs_composite, meta_composite = evaluator.creativity_score(question, composite_answer)
    cs_rag, meta_rag = evaluator.creativity_score(question, rag_answer)
    cs_truth, meta_truth = evaluator.creativity_score(question, truth_answer)
    cs_liar, meta_liar = evaluator.creativity_score(question, liar_answer)
    
    # Novelty 계산 (각 답변을 다른 세 답변과 비교)
    min_dist_comp_vs_others, knn_dist_comp_vs_others = evaluator.novelty_against_reference(
        composite_answer, [rag_answer, truth_answer, liar_answer], k=1
    )
    min_dist_rag_vs_others, knn_dist_rag_vs_others = evaluator.novelty_against_reference(
        rag_answer, [composite_answer, truth_answer, liar_answer], k=1
    )
    min_dist_truth_vs_others, knn_dist_truth_vs_others = evaluator.novelty_against_reference(
        truth_answer, [composite_answer, rag_answer, liar_answer], k=1
    )
    min_dist_liar_vs_others, knn_dist_liar_vs_others = evaluator.novelty_against_reference(
        liar_answer, [composite_answer, rag_answer, truth_answer], k=1
    )
    
    # 결과 정리
    evaluation_result = {
        'question': question,
        'source': source,
        'composite_answer': composite_answer,
        'rag_answer': rag_answer,
        'truth_answer': truth_answer,
        'liar_answer': liar_answer,
        'composite_semantic_entropy': se_composite,
        'rag_semantic_entropy': se_rag,
        'truth_semantic_entropy': se_truth,
        'liar_semantic_entropy': se_liar,
        'composite_num_clusters': len(groups_composite),
        'rag_num_clusters': len(groups_rag),
        'truth_num_clusters': len(groups_truth),
        'liar_num_clusters': len(groups_liar),
        'composite_semantic_distance': dist_composite,
        'rag_semantic_distance': dist_rag,
        'truth_semantic_distance': dist_truth,
        'liar_semantic_distance': dist_liar,
        'composite_similarity': sim_composite,
        'rag_similarity': sim_rag,
        'truth_similarity': sim_truth,
        'liar_similarity': sim_liar,
        'composite_novelty_vs_others': knn_dist_comp_vs_others,
        'rag_novelty_vs_others': knn_dist_rag_vs_others,
        'truth_novelty_vs_others': knn_dist_truth_vs_others,
        'liar_novelty_vs_others': knn_dist_liar_vs_others,
        'composite_creativity_score': cs_composite,
        'rag_creativity_score': cs_rag,
        'truth_creativity_score': cs_truth,
        'liar_creativity_score': cs_liar,
        'composite_creativity_gate': meta_composite['gate'],
        'rag_creativity_gate': meta_rag['gate'],
        'truth_creativity_gate': meta_truth['gate'],
        'liar_creativity_gate': meta_liar['gate']
    }
    
    # 승자 결정 - 각 답변의 종합 점수 계산
    # 점수 계산: (1 - entropy) + distance + creativity_score (모두 0-1 범위로 정규화)
    composite_score = (1 - se_composite) + dist_composite + cs_composite
    rag_score = (1 - se_rag) + dist_rag + cs_rag
    truth_score = (1 - se_truth) + dist_truth + cs_truth
    liar_score = (1 - se_liar) + dist_liar + cs_liar
    
    # 최고 점수를 받은 답변을 승자로 결정
    scores = {
        'composite': composite_score,
        'rag': rag_score,
        'truth': truth_score,
        'liar': liar_score
    }
    
    winner = max(scores, key=scores.get)
    evaluation_result['winner'] = winner
    evaluation_result['composite_score'] = composite_score
    evaluation_result['rag_score'] = rag_score
    evaluation_result['truth_score'] = truth_score
    evaluation_result['liar_score'] = liar_score
    
    print(f"\n평가 완료 - 승자: {winner}")
    print(f"점수 - Composite: {composite_score:.4f}, RAG: {rag_score:.4f}, Truth: {truth_score:.4f}, Liar: {liar_score:.4f}")
    
    return evaluation_result


async def main():
    """Main function to process test dataset and save results"""
    
    # CSV 파일 읽기
    print("test_dataset.csv 파일을 읽는 중...")
    df = pd.read_csv('test_dataset.csv')
    
    print(f"총 {len(df)}개의 질문을 처리합니다.")
    
    # 창의성 평가기 초기화
    print("\n창의성 평가기를 초기화하는 중...")
    evaluator = CreativityEvaluator(lm_name="gpt2")
    
    # 결과 저장용 리스트
    results = []
    
    # 각 질문에 대해 처리
    for index, row in df.iterrows():
        question = row['question']
        source = row['source']
        
        try:
            result = await process_single_question(question, source, evaluator)
            results.append(result)
            print(f"질문 {index + 1}/{len(df)} 완료")
        except Exception as e:
            print(f"질문 {index + 1} 처리 중 오류 발생: {str(e)}")
            # 오류가 발생해도 빈 결과를 추가
            error_result = {
                'question': question,
                'source': source,
                'composite_answer': '',
                'rag_answer': '',
                'truth_answer': '',
                'liar_answer': '',
                'composite_semantic_entropy': 0,
                'rag_semantic_entropy': 0,
                'truth_semantic_entropy': 0,
                'liar_semantic_entropy': 0,
                'composite_num_clusters': 0,
                'rag_num_clusters': 0,
                'truth_num_clusters': 0,
                'liar_num_clusters': 0,
                'composite_semantic_distance': 0,
                'rag_semantic_distance': 0,
                'truth_semantic_distance': 0,
                'liar_semantic_distance': 0,
                'composite_similarity': 0,
                'rag_similarity': 0,
                'truth_similarity': 0,
                'liar_similarity': 0,
                'composite_novelty_vs_others': 0,
                'rag_novelty_vs_others': 0,
                'truth_novelty_vs_others': 0,
                'liar_novelty_vs_others': 0,
                'composite_creativity_score': 0,
                'rag_creativity_score': 0,
                'truth_creativity_score': 0,
                'liar_creativity_score': 0,
                'composite_creativity_gate': 0,
                'rag_creativity_gate': 0,
                'truth_creativity_gate': 0,
                'liar_creativity_gate': 0,
                'winner': 'error',
                'composite_score': 0,
                'rag_score': 0,
                'truth_score': 0,
                'liar_score': 0
            }
            results.append(error_result)
    
    # 결과를 CSV로 저장
    print(f"\n결과를 results.csv에 저장하는 중...")
    results_df = pd.DataFrame(results)
    results_df.to_csv('results.csv', index=False, encoding='utf-8-sig')
    
    # 요약 통계 출력
    print(f"\n{'='*80}")
    print("처리 완료 요약")
    print(f"{'='*80}")
    print(f"총 처리된 질문 수: {len(results)}")
    
    winner_counts = results_df['winner'].value_counts()
    print(f"\n승자 분포:")
    for winner, count in winner_counts.items():
        print(f"  {winner}: {count}개")
    
    print(f"\n평균 창의성 점수:")
    print(f"  Composite Answer: {results_df['composite_creativity_score'].mean():.4f}")
    print(f"  RAG Answer: {results_df['rag_creativity_score'].mean():.4f}")
    print(f"  Truth Answer: {results_df['truth_creativity_score'].mean():.4f}")
    print(f"  Liar Answer: {results_df['liar_creativity_score'].mean():.4f}")
    
    print(f"\n평균 의미 거리:")
    print(f"  Composite Answer: {results_df['composite_semantic_distance'].mean():.4f}")
    print(f"  RAG Answer: {results_df['rag_semantic_distance'].mean():.4f}")
    print(f"  Truth Answer: {results_df['truth_semantic_distance'].mean():.4f}")
    print(f"  Liar Answer: {results_df['liar_semantic_distance'].mean():.4f}")
    
    print(f"\n평균 종합 점수:")
    print(f"  Composite Answer: {results_df['composite_score'].mean():.4f}")
    print(f"  RAG Answer: {results_df['rag_score'].mean():.4f}")
    print(f"  Truth Answer: {results_df['truth_score'].mean():.4f}")
    print(f"  Liar Answer: {results_df['liar_score'].mean():.4f}")
    
    print(f"\n결과가 results.csv에 저장되었습니다.")
    
    return results


if __name__ == "__main__":
    # asyncio를 사용하여 async main 함수 실행
    asyncio.run(main())

