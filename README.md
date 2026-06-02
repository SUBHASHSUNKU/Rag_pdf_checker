# RAG Research Assistant with AI Agent

An intelligent Retrieval-Augmented Generation (RAG) system that combines document retrieval, vector search, web search, and LLM-based reasoning to answer research-oriented queries effectively.

---

## Overview

This project implements a research assistant capable of:

* Reading and understanding research papers
* Retrieving relevant document context
* Performing semantic vector search
* Accessing real-time web information
* Dynamically using tools through an AI Agent

The system is built using LangChain, ChromaDB, HuggingFace embeddings, Gemini LLM, and Tavily Search.

---

## Key Features

### Document Processing

* Loads PDF research papers using PyPDFLoader
* Splits large documents into manageable chunks
* Maintains contextual overlap for better retrieval

### Semantic Search

* Generates embeddings using HuggingFace Sentence Transformers
* Stores embeddings in ChromaDB
* Performs similarity-based retrieval

### AI Agent System

* Uses LangChain Agent architecture
* Dynamically decides when to use tools
* Combines document retrieval with web search

### Web Search Integration

* Tavily Search integration for recent information
* Useful for topics not present in the uploaded document

### LLM Integration

* Powered by Gemini 2.5 Flash
* Context-aware response generation
* Research-oriented conversational workflow

---

## Tech Stack

| Component       | Technology                        |
| --------------- | --------------------------------- |
| Language        | Python                            |
| Framework       | LangChain                         |
| Vector Database | ChromaDB                          |
| Embeddings      | HuggingFace Sentence Transformers |
| LLM             | Gemini 2.5 Flash                  |
| Web Search      | Tavily Search                     |
| PDF Processing  | PyPDF                             |

---

## Project Workflow

1. Load research paper PDF
2. Split text into chunks
3. Generate vector embeddings
4. Store embeddings in ChromaDB
5. Retrieve relevant context using similarity search
6. Pass context to the LLM
7. AI Agent decides whether additional tools are needed
8. Generate final response

---

## Example Query

```python
Compare the attention mechanism from the paper with recent improvements like Flash Attention and suggest which approach is better for a college project.
```

The system:

* Retrieves relevant context from the paper
* Searches for modern improvements if required
* Uses the AI Agent to combine both sources
* Generates an informed response

---

## Future Improvements

* Multi-document support
* Conversational memory
* Streamlit or Gradio frontend
* Hybrid search (BM25 + Vector Search)
* Reranking pipelines
* Citation-aware responses

---

## Installation

```bash
pip install -U langchain-community pypdf
pip install -U langchain-text-splitters
pip install -U langchain langchain-huggingface sentence_transformers
pip install -U langchain-chroma
pip install langchain-tavily
pip install -U langchain-google-genai
```

---

## Author

Built as a learning project to explore:

* Retrieval-Augmented Generation (RAG)
* AI Agents
* Vector Databases
* Tool-Using LLM Systems
* Modern LLM Application Development
