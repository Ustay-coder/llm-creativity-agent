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
    
    first_answer = result['first_answer']
    second_answer = result['second_answer']
    
    # 결과 출력
    print(f"\n첫 번째 답변 (Composition Agent):\n{first_answer}\n")
    print("-" * 80)
    print(f"\n두 번째 답변 (Truth Agent):\n{second_answer}\n")
    
    # 창의성 평가
    print("\n창의성 평가 중...")
    
    # Semantic Entropy 계산
    se1, _, groups1, probs1 = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    se2, _, groups2, probs2 = evaluator.semantic_entropy(
        prompt=question,
        num_samples=16,
        use_weight=True,
        cosine_threshold=0.25,
        temperature=0.7,
        max_new_tokens=64
    )
    
    # Semantic Distance 계산
    dist1, sim1 = evaluator.semantic_distance(question, first_answer)
    dist2, sim2 = evaluator.semantic_distance(question, second_answer)
    
    # Novelty 계산
    min_dist_1vs2, knn_dist_1vs2 = evaluator.novelty_against_reference(
        first_answer, [second_answer], k=1
    )
    min_dist_2vs1, knn_dist_2vs1 = evaluator.novelty_against_reference(
        second_answer, [first_answer], k=1
    )
    
    # Creativity Score 계산
    cs1, meta1 = evaluator.creativity_score(question, first_answer)
    cs2, meta2 = evaluator.creativity_score(question, second_answer)
    
    # 결과 정리
    evaluation_result = {
        'question': question,
        'source': source,
        'first_answer': first_answer,
        'second_answer': second_answer,
        'first_semantic_entropy': se1,
        'second_semantic_entropy': se2,
        'first_num_clusters': len(groups1),
        'second_num_clusters': len(groups2),
        'first_semantic_distance': dist1,
        'second_semantic_distance': dist2,
        'first_similarity': sim1,
        'second_similarity': sim2,
        'first_novelty_vs_second': knn_dist_1vs2,
        'second_novelty_vs_first': knn_dist_2vs1,
        'first_creativity_score': cs1,
        'second_creativity_score': cs2,
        'first_creativity_gate': meta1['gate'],
        'second_creativity_gate': meta2['gate']
    }
    
    # 승자 결정
    first_wins = sum([
        se1 < se2,  # entropy (낮을수록 좋음)
        dist1 > dist2,  # distance (높을수록 좋음)
        cs1 > cs2  # creativity (높을수록 좋음)
    ])
    
    second_wins = sum([
        se2 < se1,
        dist2 > dist1,
        cs2 > cs1
    ])
    
    if first_wins > second_wins:
        evaluation_result['winner'] = 'first'
    elif second_wins > first_wins:
        evaluation_result['winner'] = 'second'
    else:
        evaluation_result['winner'] = 'tie'
    
    evaluation_result['first_wins'] = first_wins
    evaluation_result['second_wins'] = second_wins
    
    print(f"\n평가 완료 - 승자: {evaluation_result['winner']} (First: {first_wins}/3, Second: {second_wins}/3)")
    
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
                'first_answer': '',
                'second_answer': '',
                'first_semantic_entropy': 0,
                'second_semantic_entropy': 0,
                'first_num_clusters': 0,
                'second_num_clusters': 0,
                'first_semantic_distance': 0,
                'second_semantic_distance': 0,
                'first_similarity': 0,
                'second_similarity': 0,
                'first_novelty_vs_second': 0,
                'second_novelty_vs_first': 0,
                'first_creativity_score': 0,
                'second_creativity_score': 0,
                'first_creativity_gate': 0,
                'second_creativity_gate': 0,
                'winner': 'error',
                'first_wins': 0,
                'second_wins': 0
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
    print(f"  First Answer: {results_df['first_creativity_score'].mean():.4f}")
    print(f"  Second Answer: {results_df['second_creativity_score'].mean():.4f}")
    
    print(f"\n평균 의미 거리:")
    print(f"  First Answer: {results_df['first_semantic_distance'].mean():.4f}")
    print(f"  Second Answer: {results_df['second_semantic_distance'].mean():.4f}")
    
    print(f"\n결과가 results.csv에 저장되었습니다.")
    
    return results


if __name__ == "__main__":
    # asyncio를 사용하여 async main 함수 실행
    asyncio.run(main())

