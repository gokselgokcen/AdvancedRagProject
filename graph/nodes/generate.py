from certifi import contents

from graph.chains.generation import generation_chain
from graph.state import GraphState
from typing import Any, Dict

def generate(state: GraphState) -> Dict[str, Any]:
    print("---GENERATING---")
    question = state["question"]
    document = state["documents"]

    generation =generation_chain.invoke(
        {"context": document,"question":question}
    )
    return {"generation":generation,"question":question,"documents":document}