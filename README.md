# DocuMind - AI-Powered Document Intelligence
## Live Demo

Try DocuMind here:

**[Launch DocuMind](https://thr92qjucpxwqp3kukcys3.streamlit.app/)**
> Note: The deployed application starts with an empty document collection.
> Upload your own PDF or DOCX files to begin using DocuMind.

Upload your PDF or DOCX documents and ask questions
to receive AI-generated answers with source citations.

DocuMind is an AI-powered document intelligence platform that allows users to upload PDF and DOCX documents, ask questions in natural language, and receive context-aware answers grounded in their document collection.

The application uses Retrieval-Augmented Generation (RAG), hybrid search, and source citations to make document exploration easier and more reliable.

## Key Features

- **Multi-format document ingestion:** Upload PDF and DOCX documents.
- **Large PDF support:** Extract text while preserving page-level metadata.
- **OCR support:** Extract text from scanned PDF pages using Tesseract OCR.
- **Document chunking:** Split documents into manageable text chunks for retrieval.
- **Semantic search:** Generate embeddings using the BGE-small English embedding model.
- **Hybrid retrieval:** Combine FAISS vector search and BM25 keyword search using Reciprocal Rank Fusion.
- **AI-powered answers:** Generate document-grounded responses using Google Gemini.
- **Source citations:** Display document names and page references for retrieved evidence.
- **Conversational memory:** Support follow-up questions within a conversation.
- **Out-of-scope handling:** Abstain when relevant information is not available in the retrieved documents.
- **Document management:** View indexed documents and remove documents from the collection.
- **Performance monitoring:** Track retrieval and generation latency, CPU, RAM, and disk usage.
- **Evaluation:** Includes retrieval evaluation utilities and conversation-memory tests.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| LLM | Google Gemini |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Vector database/index | FAISS |
| Keyword retrieval | BM25 |
| Retrieval architecture | Hybrid RAG |
| Document formats | PDF, DOCX |
| OCR | Tesseract |
| Testing | Python unittest |

## Project Architecture

```text
DocuMind/
│
├── app.py
├── config/
│   └── settings.py
│
├── src/
│   ├── evaluation/
│   │   ├── rag_evaluator.py
│   │   └── run_evaluation.py
│   │
│   ├── generation/
│   │   ├── llm.py
│   │   └── rag_pipeline.py
│   │
│   ├── ingestion/
│   │   ├── chunker.py
│   │   ├── document_loader.py
│   │   ├── document_processor.py
│   │   ├── embeddings.py
│   │   └── ocr.py
│   │
│   ├── monitoring/
│   │   ├── latency_tracker.py
│   │   └── system_monitor.py
│   │
│   └── retrieval/
│       ├── hybrid_search.py
│       ├── reranker.py
│       └── vector_store.py
│
├── tests/
│   └── test_conversation_memory.py
│
├── .streamlit/
│   └── config.toml
│
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/kavanambennur26/DocuMind-.git
cd DocuMind-
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
LLM_PROVIDER=gemini
```

Never commit your actual API key to GitHub.

### 5. Configure OCR

Install Tesseract OCR if you need to process scanned PDF documents.

Make sure the Tesseract executable is accessible to your application.

### 6. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.
## Deployment

DocuMind is deployed using Streamlit Community Cloud.

- Platform: Streamlit Community Cloud
- Repository: GitHub
- Branch: main
- Entry point: app.py
- LLM provider: Google Gemini
- API credentials: Configured using Streamlit Secrets

Live application:
https://thr92qjucpxwqp3kukcys3.streamlit.app/

## How It Works

1. **Upload:** Users upload PDF or DOCX documents.
2. **Extraction:** DocuMind extracts document text and relevant metadata, including page numbers.
3. **Chunking:** Extracted content is divided into smaller text segments.
4. **Embedding:** Text segments are converted into vector embeddings.
5. **Indexing:** Embeddings are stored in FAISS, with keyword retrieval supported by BM25.
6. **Retrieval:** Hybrid search identifies relevant document passages.
7. **Generation:** Gemini generates a response using retrieved context.
8. **Citations:** The interface displays supporting document and page references.

## Testing

Run the available conversation-memory tests:

```bash
python -m unittest discover -s tests -v
```

The project also includes retrieval evaluation utilities under `src/evaluation/`.

## Project Limitations

- Gemini-powered generation requires a configured API key and internet access.
- Answer quality depends on document extraction and retrieval relevance.
- OCR quality depends on the scanned document's image quality and language support.
- Retrieval evaluation results depend on the evaluation dataset and should not be interpreted as universal accuracy guarantees.
- Docker and AWS deployment are not included in the current repository version.

## Future Enhancements

- AWS EC2 deployment.
- Amazon S3 document storage.
- AWS Lambda-based asynchronous document processing.
- Optional offline local LLM support.
- Expanded multi-document retrieval evaluation.
- Further retrieval and response-quality optimization.

## Project Information

**Project:** DocuMind — AI-Powered Document Intelligence  
**Portfolio:** Glowlogics AI Internship Projects  
**Developer:** Kavana Bennur  
**GitHub:** https://github.com/kavanambennur26/DocuMind-

---

*Built as an AI internship portfolio project to explore Retrieval-Augmented Generation, document intelligence, and conversational AI.*