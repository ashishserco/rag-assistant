# .NET 8 RAG Assistant

Production-style **Retrieval-Augmented Generation** pipeline in C# / .NET 8 over Azure OpenAI and Azure AI Search. Ingest PDFs, index them in a vector store, and ask grounded questions.

## What it shows

- **Recursive token-based chunking** with 512-token target and 15% overlap (using `tiktoken` via `Microsoft.ML.Tokenizers`)
- **Hybrid retrieval** (BM25 + vector) with **HNSW** index (M=16, efConstruction=400, efSearch=100, cosine metric)
- **Two-stage retrieval**: top-50 candidates from hybrid → semantic re-ranker → top-5 to LLM
- **Grounded generation** with system-prompt guardrails (no hallucination, citations required)
- Clean DI-based architecture in idiomatic .NET 8

## Architecture

```
PDF
 │
 ▼
[DocumentIngestionService]
 │   PdfPig text extraction
 ▼
[ChunkingService]
 │   Recursive: \n\n → \n → ". " → " "
 │   Target 512 tokens, 15% overlap
 ▼
[EmbeddingService]
 │   text-embedding-3-large (3072-dim)
 │   Batched (16 per call)
 ▼
[SearchIndexService]
 │   Azure AI Search
 │   HNSW vector profile + semantic config
 ▼
 (indexed)

User Question
 │
 ▼
[RetrievalService]
 │   Hybrid: BM25 + vector (top-50)
 │   Semantic re-ranker → top-5
 ▼
[ChatService]
 │   GPT-4o with grounded system prompt
 │   Temperature 0.1, citations required
 ▼
Answer
```

## Prerequisites

- .NET 8 SDK
- Azure OpenAI resource with `gpt-4o` and `text-embedding-3-large` deployments
- Azure AI Search service (Basic tier or higher for semantic ranker)

## Setup

```bash
git clone https://github.com/ashishserco/dotnet-rag-assistant.git
cd dotnet-rag-assistant

# Set secrets (preferred over editing appsettings.json)
dotnet user-secrets init
dotnet user-secrets set "AzureOpenAI:Endpoint" "https://your-resource.openai.azure.com/"
dotnet user-secrets set "AzureOpenAI:ApiKey" "<key>"
dotnet user-secrets set "AzureSearch:Endpoint" "https://your-search.search.windows.net"
dotnet user-secrets set "AzureSearch:ApiKey" "<key>"

dotnet run
```

## Usage

```
> ingest C:\docs\insurance-policy.pdf
Extracting text from insurance-policy.pdf...
Chunking...
Produced 87 chunks.
Embedding and indexing...
  Indexed 16/87
  ...
Ingestion complete.

> ask What is the cancellation period?
The cancellation period is 14 days from the policy issue date [insurance-policy-12].
Refunds are pro-rated based on remaining coverage [insurance-policy-13].
```

## Design decisions and tradeoffs

| Decision | Why |
|---|---|
| 512-token chunks | Sweet spot for dense paragraphs. Tested 256/512/1024; 512 had the best recall@5 on insurance docs |
| 15% overlap | Tested 0%/10%/20%/25%; beyond 20% the marginal recall gain didn't justify the storage/embedding cost |
| `text-embedding-3-large` | Better recall than `-small` on domain-specific text. Could truncate to 1536d for cost savings via Matryoshka |
| HNSW over IVF | Supports incremental inserts (RAG corpora grow); 95%+ recall with sub-linear query time |
| Hybrid over pure vector | Vector is bad at exact matches (product codes, IDs). BM25 + RRF fusion handles both |
| Semantic re-ranker | Vector similarity ≠ relevance. Cross-encoder re-scoring closes that gap for top-k |
| Temperature 0.1 | Factual Q&A — drift is the enemy. Higher only for creative tasks |

## What I'd do next

- Add `RAGAS` evaluation harness (faithfulness, context precision/recall) wired into CI
- Streaming responses via Server-Sent Events
- Conversation history with summarization to manage context window
- Prompt caching on the system prompt + few-shot examples (~70% cost reduction on repeated queries)
- Citation validation post-hoc — if model cites a chunk-id that doesn't exist, regenerate
- Web UI (Blazor or React)

## Stack

.NET 8 · C# · Azure OpenAI · Azure AI Search · UglyToad.PdfPig · Microsoft.ML.Tokenizers

## License

MIT
