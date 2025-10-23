import asyncio
from dotenv import load_dotenv
from workflow import run_workflow, WorkflowInput

# Load environment variables from .env file
load_dotenv()


async def main():
    """Main function to run the workflow"""
    
    # 사용자 질문 입력받기
    user_question = input("질문을 입력하세요: ")
    
    # WorkflowInput 객체 생성
    workflow_input = WorkflowInput(input_as_text=user_question)
    
    # workflow 실행
    print("\n워크플로우를 실행 중입니다...\n")
    result = await run_workflow(workflow_input)
    
    # 결과 출력
    print("=" * 80)
    print("실행 결과:")
    print("=" * 80)
    print(f"\n첫 번째 답변 (Composition Agent):\n{result['first_answer']}\n")
    print("-" * 80)
    print(f"\n두 번째 답변 (Truth Agent):\n{result['second_answer']}\n")
    print("=" * 80)
    
    return result


if __name__ == "__main__":
    # asyncio를 사용하여 async main 함수 실행
    asyncio.run(main())

