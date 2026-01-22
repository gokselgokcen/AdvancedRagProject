from langchain_core.runnables import RunnableSequence
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field

from graph.chains.retrival_grader import structured_llm_grader


class answer_grader(BaseModel):

    binary_score: bool = Field(
        description="Answer addresses the question 'yes' or 'no'"
    )

llm = ChatOpenAI(temperature=0)
structured_llm_grader=llm.with_structured_output(answer_grader)

system_prompt="""
You are a grader assessing whether an answer addresses / resolves a question 
\n Give a binary score 'yes' or 'no'. Yes' means that the answer resolves the question.
"""
answer_prompt=ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "User question: \n\n {question} \n\n LLM generation: {generation}")
    ]
)
answer_grader: RunnableSequence = answer_prompt | structured_llm_grader