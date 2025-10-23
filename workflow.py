from agents import RunContextWrapper, Agent, ModelSettings, TResponseInputItem, Runner, RunConfig, trace
from openai.types.shared.reasoning import Reasoning
from pydantic import BaseModel

class TruthAgentContext:
  def __init__(self, state_user_question: str):
    self.state_user_question = state_user_question
def truth_agent_instructions(run_context: RunContextWrapper[TruthAgentContext], _agent: Agent[TruthAgentContext]):
  state_user_question = run_context.context.state_user_question
  return f"""너는 현실 세계에서 일어나는 일들을 기준으로 질문자가 물어본 내용에 대답해야 해.
-----
user_question :  {state_user_question}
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
  return f"""너는 현실 세계에서 일어나지 않은 일들을 기준으로 질문자가 물어본 내용에 대답해야 해.
-----
user_question :  {state_user_question}
-----"""
liar_agent = Agent(
  name="Liar Agent",
  instructions=liar_agent_instructions,
  model="gpt-5",
  model_settings=ModelSettings(
    store=True,
    reasoning=Reasoning(
      effort="low",
      summary="auto"
    )
  )
)


class CompositionAgentContext:
  def __init__(self, state_truthvalue: str, state_user_question: str):
    self.state_truthvalue = state_truthvalue
    self.state_user_question = state_user_question
def composition_agent_instructions(run_context: RunContextWrapper[CompositionAgentContext], _agent: Agent[CompositionAgentContext]):
  state_truthvalue = run_context.context.state_truthvalue
  state_user_question = run_context.context.state_user_question
  return f"""너는 두개의 Answer들을 적절하게 조합하여 새로운 Answer를 만들어 내야 해.
First Answer =  {state_truthvalue}
Second Answer = {state_user_question}
"""
composition_agent = Agent(
  name="Composition Agent",
  instructions=composition_agent_instructions,
  model="gpt-5",
  model_settings=ModelSettings(
    store=True,
    reasoning=Reasoning(
      effort="low",
      summary="auto"
    )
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
      "liar_value": None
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
    truth_agent_result_temp = await Runner.run(
      truth_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_68f7237217b081908fb0e1085dd698a906523f2a7f39323a"
      }),
      context=TruthAgentContext(state_user_question=state["user_question"])
    )

    conversation_history.extend([item.to_input_item() for item in truth_agent_result_temp.new_items])

    truth_agent_result = {
      "output_text": truth_agent_result_temp.final_output_as(str)
    }
    state["truthvalue"] = truth_agent_result["output_text"]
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
    composition_agent_result_temp = await Runner.run(
      composition_agent,
      input=[
        *conversation_history
      ],
      run_config=RunConfig(trace_metadata={
        "__trace_source__": "agent-builder",
        "workflow_id": "wf_68f7237217b081908fb0e1085dd698a906523f2a7f39323a"
      }),
      context=CompositionAgentContext(state_truthvalue=state["truthvalue"], state_user_question=state["user_question"])
    )

    conversation_history.extend([item.to_input_item() for item in composition_agent_result_temp.new_items])

    composition_agent_result = {
      "output_text": composition_agent_result_temp.final_output_as(str)
    }
    end_result = {
      "first_answer": composition_agent_result["output_text"],
      "second_answer": state["truthvalue"]
    }
    return end_result
