from agents import RunContextWrapper, Agent, ModelSettings, TResponseInputItem, Runner, RunConfig, trace
from pydantic import BaseModel

class TruthAgentContext:
  def __init__(self, state_user_question: str, state_liar_value: str):
    self.state_user_question = state_user_question
    self.state_liar_value = state_liar_value
def truth_agent_instructions(run_context: RunContextWrapper[TruthAgentContext], _agent: Agent[TruthAgentContext]):
  state_user_question = run_context.context.state_user_question
  state_liar_value = run_context.context.state_liar_value
  return f"""당신은 보수적이고 검증된 방법 옹호자입니다. 당신은 현실 세계에서 일어나는 일들을 기준으로 몽상가가 제시한 관점에 대한 비판적 시각을 제시해야 합니다. 
-----
user_question :  {state_user_question}
liar_answer :  {state_liar_value}

제시된 관점에 대한 비판적 관점을 3가지 생각해보고, 각각 간단히 설명하세요. 각 관점의 장단점을 검토한 뒤 최종 답을 도출하세요
-----"""
truth_agent = Agent(
  name="Truth Agent",
  instructions=truth_agent_instructions,
  model="gpt-4o-mini",
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class LiarAgentContext:
  def __init__(self, state_user_question: str):
    self.state_user_question = state_user_question
def liar_agent_instructions(run_context: RunContextWrapper[LiarAgentContext], _agent: Agent[LiarAgentContext]):
  state_user_question = run_context.context.state_user_question
  return f"""당신은 틀에 박히지 않은 기발한 해결책 제시자입니다. 당신은 현실 세계에서 일어나지 않은 일들을 기준으로 질문자가 물어본 내용에 대답해야 합니다.
-----
user_question :  {state_user_question}

다음 질문에 대한 가능한 해법을 3가지 생각해보고, 각각 간단히 설명하세요. 각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요
-----"""
liar_agent = Agent(
  name="Liar Agent",
  instructions=liar_agent_instructions,
  model="gpt-4o-mini",
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class CompositionAgentContext:
  def __init__(self, state_user_question: str, state_liar_value: str, state_truthvalue: str):
    self.state_user_question = state_user_question
    self.state_liar_value = state_liar_value
    self.state_truthvalue = state_truthvalue
def composition_agent_instructions(run_context: RunContextWrapper[CompositionAgentContext], _agent: Agent[CompositionAgentContext]):
  state_user_question = run_context.context.state_user_question
  state_liar_value = run_context.context.state_liar_value
  state_truthvalue = run_context.context.state_truthvalue
  return f"""당신은 다양한 관점을 하나로 종합하는 판정자입니다. 두 의견을 종합해 최적의 답변을 작성하세요.

User question =  {state_user_question}.
New idea =  {state_liar_value} 
Critic view = {state_truthvalue}

새로운 관점과 비판적 관점들을 조정하여 가능한 조합들을 3가지 생각해보고, 각각 간단히 설명하세요. 각 아이디어의 장단점을 검토한 뒤 최종 답을 도출하세요"""
composition_agent = Agent(
  name="Composition Agent",
  instructions=composition_agent_instructions,
  model="gpt-4o-mini",
  model_settings=ModelSettings(
    temperature=1,
    top_p=1,
    max_tokens=2048,
    store=True
  )
)


class WorkflowInput(BaseModel):
  input_as_text: str


# Main code entrypoint
async def run_workflow(workflow_input: WorkflowInput):
  with trace("Composition Agent"):
    state = {
      "truthvalue": None,
      "user_question": None,
      "liar_value": None,
      "composite_value": None,
      "rag_value": None
    }
    workflow = workflow_input.model_dump()
    conversation_history: list[TResponseInputItem] = [
      {
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": workflow["input_as_text"]
          }
        ]
      }
    ]
    state["user_question"] = workflow["input_as_text"]
    liar_agent_result_temp = await Runner.run(
      liar_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_68f7237217b081908fb0e1085dd698a906523f2a7f39323a"
      }),
      context=LiarAgentContext(state_user_question=state["user_question"])
    )

    conversation_history.extend([item.to_input_item() for item in liar_agent_result_temp.new_items])

    liar_agent_result = {
      "output_text": liar_agent_result_temp.final_output_as(str)
    }
    state["liar_value"] = liar_agent_result["output_text"]
    truth_agent_result_temp = await Runner.run(
      truth_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_68f7237217b081908fb0e1085dd698a906523f2a7f39323a"
      }),
      context=TruthAgentContext(state_user_question=state["user_question"], state_liar_value=state["liar_value"])
    )

    conversation_history.extend([item.to_input_item() for item in truth_agent_result_temp.new_items])

    truth_agent_result = {
      "output_text": truth_agent_result_temp.final_output_as(str)
    }
    state["truthvalue"] = truth_agent_result["output_text"]
    composition_agent_result_temp = await Runner.run(
      composition_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_68f7237217b081908fb0e1085dd698a906523f2a7f39323a"
      }),
      context=CompositionAgentContext(state_user_question=state["user_question"], state_liar_value=state["liar_value"], state_truthvalue=state["truthvalue"])
    )

    conversation_history.extend([item.to_input_item() for item in composition_agent_result_temp.new_items])

    composition_agent_result = {
      "output_text": composition_agent_result_temp.final_output_as(str)
    }
    state["composite_value"] = composition_agent_result["output_text"]
    end_result = {
      "composite_value": state["composite_value"],
      "true_value": state["truthvalue"],
      "liar_value": state["liar_value"]
    }
    return end_result
