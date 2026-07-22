using Azure.Search.Documents;
using Azure.Search.Documents.Models;

namespace RagAssistant.Services;

/// <summary>
/// Two-stage retrieval:
///   1. Hybrid search (BM25 + vector) returns top-50 candidates
///   2. Azure semantic re-ranker scores those and we keep top-5 for the LLM
/// </summary>
public class RetrievalService {
    private readonly SearchIndexService _indexService;
    private readonly EmbeddingService _embeddings;

    public RetrievalService(SearchIndexService indexService, EmbeddingService embeddings) {
        _indexService = indexService;
        _embeddings = embeddings;
    }

    public async Task<List<RetrievedChunk>> RetrieveAsync(string query, int topK = 5) {
        var queryVector = await _embeddings.EmbedAsync(query);

        var options = new SearchOptions {
            Size = 50,
            QueryType = SearchQueryType.Semantic,
            SemanticSearch = new SemanticSearchOptions {
                SemanticConfigurationName = "semantic-config",
                QueryCaption = new(QueryCaptionType.Extractive)
            },
            VectorSearch = new VectorSearchOptions {
                Queries = {
                    new VectorizedQuery(queryVector) {
                        KNearestNeighborsCount = 50,
                        Fields = { "contentVector" }
                    }
                }
            }
        };

        options.Select.Add("id");
        options.Select.Add("source");
        options.Select.Add("content");

        var response = await _indexService.GetClient().SearchAsync<IndexedChunk>(query, options);

        var results = new List<RetrievedChunk>();
        await foreach (var hit in response.Value.GetResultsAsync()) {
            results.Add(new RetrievedChunk {
                Id = hit.Document.Id,
                Source = hit.Document.Source,
                Content = hit.Document.Content,
                Score = hit.Score ?? 0,
                RerankerScore = hit.SemanticSearch?.RerankerScore ?? 0
            });
        }

        // Use re-ranker score if available, else fall back to hybrid score
        return results
            .OrderByDescending(r => r.RerankerScore > 0 ? r.RerankerScore : r.Score)
            .Take(topK)
            .ToList();
    }
}

public class RetrievedChunk {
    public string Id { get; set; } = string.Empty;
    public string Source { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public double Score { get; set; }
    public double RerankerScore { get; set; }
}
