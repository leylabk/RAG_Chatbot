# ⚖️ DarkBot – German Consumer Rights AI Chatbot

DarkBot is an AI-powered chatbot designed to help users understand consumer rights and relevant legal information in Germany.

The project uses Retrieval-Augmented Generation (RAG) to combine document-based knowledge retrieval with large language models (LLMs), helping users find relevant information about consumer rights and understand applicable legal provisions.

## 🚀 Try DarkBot

**👉 [Open DarkBot – Live Demo](https://ragchatbot-production-7c3d3ec3.up.railway.app/)**

Users can explore questions and concerns about:
- Returning products purchased online
- Defective products and statutory warranty rights
- Consumer withdrawal rights
- Contract cancellation
- Relevant provisions of the German Civil Code (BGB)

#### ⏳ **Startup time notice**

> DarkBot runs on Railway in Serverless mode to minimize resource consumption during inactivity.
> 
> Please allow up to 4 minutes for initialization after periods of inactivity. If you encounter an "Application failed to respond" message, wait briefly and refresh the page.

## ✨ Key Features

- AI-powered answers to questions about German consumer rights
- Retrieval-Augmented Generation (RAG) for context-aware responses
- Semantic document retrieval from legal texts and PDF files
- Groq LLM integration
- Hugging Face sentence-transformer embeddings
- Adjustable Top-K retrieval parameter
- Interactive Gradio chat interface
- Conversation history and downloadable chat transcripts

## 🛠️ Technologies

- **Python** – Core application development
- **LlamaIndex** – Document processing, indexing and retrieval
- **Gradio** – Interactive user interface
- **Groq API** – LLM inference using `openai/gpt-oss-120b`
- **Hugging Face** – Text embeddings using `sentence-transformers/all-MiniLM-L6-v2`

## 📚 Knowledge Base

DarkBot uses a knowledge base containing:

- German consumer protection law summaries
- The English version of the German Civil Code (BGB)

Documents are loaded and processed to support semantic retrieval. The BGB PDF is downloaded automatically when the application starts if it is not already available.

## 🏗️ Architecture

1. **User Input:** A user submits a question through the Gradio chat interface.
2. **Document Processing:** Legal documents are loaded and divided into smaller text chunks.
3. **Embedding Generation:** Hugging Face converts text chunks into numerical vector representations.
4. **Semantic Retrieval:** LlamaIndex retrieves the most relevant chunks based on the user's question.
5. **Response Generation:** The Groq-hosted LLM generates a response using the retrieved context.
6. **User Output:** DarkBot presents a structured answer with relevant consumer rights information and applicable legal provisions.

## ⚠️ Disclaimer

DarkBot provides general legal information for educational purposes only. It does not provide legal advice and does not replace consultation with a qualified legal professional.

Legal rules may change, and individual circumstances can affect the outcome of a case. Always verify relevant legislation and seek professional advice when necessary.
