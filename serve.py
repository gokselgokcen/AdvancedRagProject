from fastapi import FastAPI
import uvicorn
from langserve import add_routes
from graph.graph import app as graph_app
from dotenv import load_dotenv
from pydantic.v1 import BaseModel, Field
import os


load_dotenv()

class GraphInput(BaseModel):
    question: str = Field(description="Ask your question...")

class GraphOutput(BaseModel):
    generation: str = Field(description="Final Answer...")

app = FastAPI(
    title="LangGraph Agent API",
    version="0.1.0",

)


add_routes(
    app,
    graph_app.with_types(input_type=GraphInput, output_type=GraphOutput),
    path="/agent",
)

if __name__ == "__main__":

    uvicorn.run(app, host="127.0.0.1", port=8000)