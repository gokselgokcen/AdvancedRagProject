from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
load_dotenv()

class RouteQuery(BaseModel):
    """
    Route a user query to most relevant datasource.
    """
    datasource: Literal["vectorstore","websearch" ]=Field(
        description="Given a user question choose to route  it websearch or vectorstore.",

    )

llm = ChatOpenAI(temperature=0)
structured_llm_router=llm.with_structured_output(RouteQuery)

system_promt="""
You are an expert routing user question to vector store or web search.
The vector store contains documents related prompt engineering, agents ,adversarial attacks.
Use the vectorestore for question on these. For all else, use web-search.
"""

route_prompt= ChatPromptTemplate.from_messages(
    [
        ("system", system_promt),
        ("human", "{question}")
    ]
)

question_router= route_prompt | structured_llm_router



if __name__ == "__main__":
    print(question_router.invoke(
        {"question" : "How to be a fbi agent? " }
    ))