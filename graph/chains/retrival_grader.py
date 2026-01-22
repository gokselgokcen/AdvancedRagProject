from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import Literal
from graph.chains.router import system_promt
from ingestion import retriever


load_dotenv()

llm = ChatOpenAI(temperature=0)

class GradeDocuments(BaseModel):
    """
    Binary score for relevance check on retrieved documents.
    """
    binary_score: str = Field(
        description="Documents are relevant  to the question 'yes' or 'no' "
    )

structured_llm_grader = llm.with_structured_output(GradeDocuments)

system_prompt = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate(
    [
        ("system", system_prompt),
        ("human", "Retrieved document :{document} User {question}")
    ]
)

retrieval_grader = grade_prompt | structured_llm_grader


"""
if __name__ == "__main__":
    user_question ="What is the Adversarial Attacks on LLMs ? "
    docs = retriever.get_relevant_documents(user_question)
    retrieved_documents = docs[0].page_content
    print(retrieval_grader.invoke(
        {"question": user_question, "document": retrieved_documents}
    ))
"""