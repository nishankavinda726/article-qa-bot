# Semantic Q&A from Web Articles

This project enables users to ask questions about web articles, and receive answers with sources. It leverages LangChain for processing, FAISS for vector search, HuggingFace embeddings for semantic understanding, and Gemini AI API for answering queries.

## Features

- Load and parse web articles using `UnstructuredURLLoader` or `WebBaseLoader`.
- Split articles into chunks for efficient processing.
- Convert text chunks into embeddings using `HuggingFaceEmbeddings`.
- Store embeddings in FAISS vector database for fast semantic search.
- Retrieve relevant chunks using semantic search for a given user query.
- Answer user queries and provide sources using `RetrievalQAWithSourcesChain` with Gemini AI.

## Usage
1. Provide the URL of the article.
2. The system will parse, chunk, and vectorize the article.
3. Ask any question related to the article.
4. Receive an answer along with source references.

## Architecture Diagram
![System Architecture](article-qa-bot.png)

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/nishankavinda726/article-qa-bot.git
   cd article-qa-bot
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Create `.env` file**

   ```
   GOOGLE_API_KEY = 'Gemini API Key'
   ```

4. **Run the application**

   ```bash
   streamlit run main.py
   ```
