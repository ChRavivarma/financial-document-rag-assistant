
# Financial Document Intelligence Assistant

A Retrieval-Augmented Generation (RAG) REST API that enables natural language querying of corporate financial reports with context-grounded answers and page-level source citations.

## Key Features

- Semantic search across a 360-page corporate annual report.
- Page-level context expansion to improve retrieval completeness.
- LLM-powered question answering with source citations.
- Regex-based citation extraction and source identifier validation.
- Structured JSON responses through a Flask REST API.
- Persistent FAISS vector indexing with separate offline ingestion.

## Tech Stack

- **Backend:** Python, Flask
- **RAG Framework:** LangChain
- **Embeddings:** all-mpnet-base-v2
- **Vector Store:** FAISS
- **LLM:** GPT-OSS 120B via Groq API
- **Document Processing:** PyPDFLoader
- **API Testing:** Postman

## Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[Text Extraction]
    B --> C[Document Chunking]
    C --> D[Embedding Generation]
    D --> E[(FAISS Index)]
    F[User Question] --> G[Flask REST API]
    G --> H[Similarity Search]
    E --> H
    H --> I[Page-Level Context Expansion]
    I --> J[Citation-Aware Prompt]
    J --> K[Groq LLM]
    K --> L[Citation Extraction]
    L --> M[JSON Response]
```

## Project Structure

```text
├── docs/
│   └── tcs.pdf
├── tcs_doc_index/
├── app.py
├── batchjob.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The PDF and FAISS index are excluded from version control and must be obtained or generated locally.

## Installation

Tested with Python 3.14.0 on Windows.

### 1. Set up the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure the API key

```powershell
$env:GROQ_API_KEY = "your_api_key"
```

### 3. Prepare the knowledge base

Download the [TCS Annual Report 2025-26](https://www.tcs.com/content/dam/tcs/investor-relations/financial-statements/2025-26/ar/annual-report-2025-2026.pdf) and save it as `docs/tcs.pdf`.

### 4. Generate the FAISS index

```bash
python batchjob.py
```

Only load trusted FAISS index files generated locally.

### 5. Start the Flask server

```bash
python app.py
```

## API Usage

**Endpoint:** `POST /tcs`

**URL:** `http://127.0.0.1:5000/tcs`

**Request:**

```json
{
  "tcs_question": "What is the employee count of TCS?"
}
```

**Example Response:**

```json
{
  "answer": "TCS had 617,437 employees at the end of FY 2026. [Source 1]",
  "sources": [
    {
      "id": "Source 1",
      "document": "TCS Annual Report 2025-26",
      "page": 108
    }
  ]
}
```

Page references correspond to PDF viewer page numbers.

## Evaluation

- Passed 20 manual test cases covering factual retrieval, numerical questions, citation accuracy and unsupported queries.
- Improved answer completeness from 75% to 100% on a board-of-directors retrieval test through page-level context expansion.
- Retrieved all eight directors without changing the embedding model, LLM or rebuilding the FAISS index.

## Future Enhancements

- React-based conversational interface.
- Multi-document support.
- Automated RAG evaluation.
- Enhanced API error handling and deployment.

## Author

Ravi Varma Chakrala
