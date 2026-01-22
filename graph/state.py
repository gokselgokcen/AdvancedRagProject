from typing import List, TypedDict

from graph.chains import generation


class GraphState(TypedDict):
    """
    Represents state of a graph
    Attributes:
        question: question
        generation: LLM generation
        web_search: whether to use web search or not
        documents: List of documents

    """
    question: str
    generation: str
    web_search: bool
    documents: List[str]
