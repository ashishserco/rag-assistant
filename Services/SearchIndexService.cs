using Azure;
using Azure.Search.Documents;
using Azure.Search.Documents.Indexes;
using Azure.Search.Documents.Indexes.Models;
using Azure.Search.Documents.Models;
using Microsoft.Extensions.Configuration;

namespace RagAssistant.Services;

public class IndexedChunk {
    public string Id { get; set; } = string.Empty;
    public string Source { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public float[] ContentVector { get; set; } = Array.Empty<float>();
}

public class SearchIndexService {
    private readonly SearchIndexClient _indexClient;
    private readonly SearchClient _searchClient;
    private readonly string _indexName;
    private const int VectorDimensions = 3072; // text-embedding-3-large

    public SearchIndexService(IConfiguration config) {
        var endpoint = config["AzureSearch:Endpoint"]
            ?? throw new InvalidOperationException("AzureSearch:Endpoint missing");
        var apiKey = config["AzureSearch:ApiKey"]
            ?? throw new InvalidOperationException("AzureSearch:ApiKey missing");
        _indexName = config["AzureSearch:IndexName"] ?? "rag-chunks";

        var cred = new AzureKeyCredential(apiKey);
        _indexClient = new SearchIndexClient(new Uri(endpoint), cred);
        _searchClient = new SearchClient(new Uri(endpoint), _indexName, cred);
    }

    public async Task EnsureIndexExistsAsync() {
        try {
            await _indexClient.GetIndexAsync(_indexName);
            return;
        } catch (RequestFailedException ex) when (ex.Status == 404) {
            // Create below
        }

        // HNSW vector profile — M=16, efConstruction=400, efSearch=100 are good defaults
        var vectorSearch = new VectorSearch {
            Algorithms = {
                new HnswAlgorithmConfiguration("hnsw-config") {
                    Parameters = new HnswParameters {
                        M = 16,
                        EfConstruction = 400,
                        EfSearch = 100,
                        Metric = VectorSearchAlgorithmMetric.Cosine
                    }
                }
            },
            Profiles = {
                new VectorSearchProfile("vector-profile", "hnsw-config")
            }
        };

        // Semantic config for re-ranking
        var semanticSearch = new SemanticSearch {
            Configurations = {
                new SemanticConfiguration("semantic-config", new SemanticPrioritizedFields {
                    ContentFields = { new SemanticField("content") }
                })
            }
        };

        var index = new SearchIndex(_indexName) {
            Fields = {
                new SimpleField("id", SearchFieldDataType.String) { IsKey = true, IsFilterable = true },
                new SimpleField("source", SearchFieldDataType.String) { IsFilterable = true, IsFacetable = true },
                new SearchableField("content") { AnalyzerName = LexicalAnalyzerName.EnMicrosoft },
                new VectorSearchField("contentVector", VectorDimensions, "vector-profile")
            },
            VectorSearch = vectorSearch,
            SemanticSearch = semanticSearch
        };

        await _indexClient.CreateIndexAsync(index);
        Console.WriteLine($"Created index '{_indexName}'.");
    }

    public async Task UploadAsync(IEnumerable<IndexedChunk> chunks) {
        var batch = IndexDocumentsBatch.Upload(chunks);
        await _searchClient.IndexDocumentsAsync(batch);
    }

    public SearchClient GetClient() => _searchClient;
}
