from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

import config
from agent.state import AgentState
from agent.prompts.behavioral import build_behavioral_prompt
from models.outputs import BehavioralOutput


def behavioral_evaluator_node(state: AgentState) -> dict:
    """
    Call Gemini with structured output to evaluate a behavioral interview answer.
    Returns raw_output (BehavioralOutput instance) on success, or sets
    evaluation_error on failure.
    """
    validated_input = state["validated_input"]
    retry_count: int = state.get("retry_count", 0)
    previous_error: str = state.get("evaluation_error", "") or ""

    retry_instruction = ""
    if retry_count > 0 and previous_error:
        retry_instruction = previous_error

    try:
        prompt = build_behavioral_prompt(validated_input, retry_instruction=retry_instruction)

        llm = ChatGoogleGenerativeAI(
            model=config.MODEL_NAME,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.2,
        )
        structured_llm = llm.with_structured_output(BehavioralOutput)
        result: BehavioralOutput = structured_llm.invoke([HumanMessage(content=prompt)])

        return {
            "raw_output": result,
            "last_prompt": prompt,
            "evaluation_error": None,
        }

    except Exception as exc:
        return {
            "raw_output": None,
            "evaluation_error": f"BehavioralEvaluator error: {exc}",
        }
