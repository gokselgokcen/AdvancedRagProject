from graph.chains.generation import generation_chain
from ingestion import retriever
from typing import Any, Dict
from graph.state import GraphState

def retrieve(state: GraphState) -> Dict[str, Any]:
    print("----Retrieving----")

    question = state["question"]
    documents = retriever.invoke(question)

    generation = generation_chain.invoke(
        {"context": documents, "question": question}
    )
    return {"question": question, "documents": documents, }