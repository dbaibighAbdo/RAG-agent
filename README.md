# 🔄 Adaptive RAG System with LangGraph

This project implements an **Adaptive Retrieval-Augmented Generation (RAG) pipeline** using [LangGraph](https://github.com/langchain-ai/langgraph).  
It integrates **routing, fallback, and self-correction strategies** inspired by recent research to improve reliability and accuracy in question answering.  

The architecture combines:
- 🧭 **Routing – Adaptive RAG **  
  Route questions to different retrieval approaches (vectorstore vs. web search).  
- 🛟 **Fallback – Corrective RAG **  
  Fallback to web search when retrieved documents are not relevant.  
- 🔁 **Self-correction – Self-RAG **  
  Detect hallucinations or unhelpful answers and re-try until a grounded response is found.  

---

## 🚀 Features
- 🧭 **Adaptive routing** between vectorstore and web search.  
- 🛟 **Fallback mechanism** when retrieved documents don’t match the query.  
- 🔁 **Self-correcting loop** that filters hallucinations and retries answers.  
- 📚 Document ingestion, chunking, and embedding with **Nomic Embeddings**.  
- ⚡ Graph-based workflow with **LangGraph** for modular orchestration.  

---

## 📌 Use Cases
- Reliable **question answering** over a knowledge base.  
- **Educational demo** for routing, fallback, and self-correction in RAG.  
- Testing **robust retrieval strategies** with LangGraph.  
- Building production-ready **adaptive RAG systems**.  

---

## 🛠️ Tech Stack
- [LangGraph](https://github.com/langchain-ai/langgraph)  
- [LangChain](https://www.langchain.com/)  
- [Ollama](https://ollama.ai/) (local LLMs such as Llama 3.2)  
- [Nomic Embeddings](https://docs.nomic.ai/)  
- [Tavily Search API](https://tavily.com/) (for web search fallback)  
- Python **3.11+**  

---

## 🧠 Workflow
The system follows a **graph-based pipeline**:

1. **Route Question**  
   - Decides between **vectorstore retrieval** or **web search**.  

2. **Retrieve & Grade Documents**  
   - Retrieve documents from vectorstore.  
   - Grade relevance to filter noisy or irrelevant results.  

3. **Generate Answer**  
   - Use retrieved context to generate an answer.  

4. **Grade Answer**  
   - Check if the answer is grounded in facts (**hallucination grading**).  
   - Verify that it addresses the user’s question.  

5. **Fallback / Self-Correction**  
   - If documents are irrelevant → **fallback to web search**.  
   - If the answer is ungrounded → **retry generation** until max retries.  

---

![System Architecture](architecture.png)

---

## 🚀 Getting Started

Follow these steps to set up and run the project:

1. Install Python 3.11 or higher
Make sure you have **Python 3.11+** installed:

```bash
python --version
```
2. Install dependencies

```bash
pip install uv
```

```bash
uv sync
```
3. Set up environment variables
Create a .env file in the root directory and configure the necessary environment variables.

💡 Example:
---- .env.example ----

4. Enable Tracing with LangSmith
LangSmith helps trace and debug your agents effectively.
Check out the:

[tracing](https://docs.smith.langchain.com/concepts/tracing).

5. (Optional) Use LangGraph Studio
You can launch an interactive development studio for LangGraph using:

```bash
langgraph dev
