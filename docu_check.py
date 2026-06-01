

!pip install -U langchain-community pypdf

from langchain_community.document_loaders import PyPDFLoader

file_path="https://arxiv.org/pdf/1706.03762"
loader=PyPDFLoader(file_path)
doc=loader.load()
print(doc)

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

def retrive_context(query:str,k:int=2):
  retrived_docs=vector_store.similarity_search(query,k=k)

  docs_content=""

  for doc in retrived_docs:
    docs_content+=f"Source:{doc.metadata}\n"
    docs_content+=f"Source:{doc.page_content}\n"


  return docs_content, retrived_docs

!pip install -U langchain-google-genai

from langchain.chat_models import init_chat_model
from google.colab import userdata

api_key=userdata.get("GEMINI-API-KEY")
model=init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=api_key,

)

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

result=docu_chat("Explain what is the use of decoders in the transformers")
print(result)
print("\n...............................................")
print(result["answer"])