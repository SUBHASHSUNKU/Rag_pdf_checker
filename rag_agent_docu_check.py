

!pip install -U langchain-community pypdf

from langchain_community.document_loaders import PyPDFLoader

file_path="https://arxiv.org/pdf/1706.03762"
loader=PyPDFLoader(file_path)
doc=loader.load()

!pip install -U langchain-text-splitters

from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)
all_splits=text_splitter.split_documents(doc)

print(len(all_splits))

!pip install -U langchain langchain-huggingface sentence_transformers

from langchain_huggingface import HuggingFaceEmbeddings
embedding_model=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
    )

!pip install -U langchain-chroma

from langchain_chroma import Chroma
vector_store=Chroma(
    collection_name="research_collections",
    embedding_function=embedding_model,
    persist_directory="./chroma_langchain_db"
)

document_ids=vector_store.add_documents(documents=all_splits)

from langchain.tools import tool

def retrive_context(query:str,k:int=2) ->str:
  """
  Retrieve information from attention is all you need paper.
  """
  retrived_docs=vector_store.similarity_search(query,k=k)

  docs_content=""

  for doc in retrived_docs:
    docs_content+=f"Source:{doc.metadata}\n"
    docs_content+=f"Source:{doc.page_content}\n"


  return docs_content, retrived_docs
retrive_from_pdf=tool(retrive_context)

!pip install langchain-tavily

from google.colab import userdata

from langchain_tavily import TavilySearch
tavily_api_key=userdata.get("TAVILY-API-KEY")

web_search_tool=TavilySearch(
    max_results=5,
    search_depth="advanced",
    tavily_api_key=tavily_api_key,
)

!pip install -U langchain-google-genai

from langchain.chat_models import init_chat_model
from google.colab import userdata
from langchain.agents import create_agent

api_key=userdata.get("GEMINI-API-KEY")
model=init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=api_key,

)

system_prompt = """You are a helpful research assistant with access
to two tools:

1. retrieve_from_pdf: Use this to find information from the
   "Attention Is All You Need" research paper

2. TavilySearch: Use this to find current information
   not in the paper (recent events, updates, etc.)

Strategy:
- For questions about the paper content -> use retrieve_from_pdf
- For questions about recent events or topics not in the paper ->
use TavilySearch
- DON'T make up things"""

agent =create_agent(
    model=model,
    tools=[retrive_from_pdf,web_search_tool],
    system_prompt=system_prompt,
)

from pprint import pprint
def docu_chat(user_query):
  context,source_docs=retrive_context(user_query,k=2)
  system_message=f"""You are a helpful chatbot.Use only the following pieces of context to answer the question. dont makeup any new information: {context}"""
  messages=[
      {"role":"system","content":system_message},
      {"role":"user","content":user_query}
  ]
  response=model.invoke(messages)
  return{
      "answer": response.content,
      "source_documents": source_docs,
      "context_used":context
  }

result=docu_chat("""Compare the attention mechanism from thre paper with recent improvements like Flash Attention,
and tell me which approach would be better for my college project""")
print(result)
print("\n...............................................")
pprint(result["answer"])

user_query_agent="""Compare the attention mechanism from thre paper with recent improvements like Flash Attention,
and tell me which approach would be better for my college project"""

response_agent=agent.invoke({
    "messages": [{"role": "user", "content": user_query_agent}]
})

pprint(response_agent["messages"][-1].content)