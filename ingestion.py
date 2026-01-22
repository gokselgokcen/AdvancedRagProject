from dotenv import load_dotenv
from langchain.text_splitter import TextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

urls=["https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
      "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
      "https://lilianweng.github.io/posts/2023-06-23-agent/"
      ]

docs = [WebBaseLoader(url).load() for url in urls]

docs_list= [item for sublist in docs for item in sublist]

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=500, chunk_overlap=0)

splits = text_splitter.split_documents(docs_list)

vectorstore= Chroma.from_documents(
    documents=splits,
    embedding=OpenAIEmbeddings(),
    collection_name="rag-chroma",
    persist_directory="./.chroma"

)
retriever= Chroma(
    collection_name="rag-chroma",
    persist_directory="./.chroma",
    embedding_function=OpenAIEmbeddings(),

).as_retriever()


#if __name__ == "__main__":
 #   print(docs_list)