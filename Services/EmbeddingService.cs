using Azure;
using Azure.AI.OpenAI;
using Microsoft.Extensions.Configuration;
using OpenAI.Embeddings;

namespace RagAssistant.Services;

public class EmbeddingService {
    private readonly EmbeddingClient _client;

    public EmbeddingService(IConfiguration config) {
        var endpoint = config["AzureOpenAI:Endpoint"]
            ?? throw new InvalidOperationException("AzureOpenAI:Endpoint missing");
        var apiKey = config["AzureOpenAI:ApiKey"]
            ?? throw new InvalidOperationException("AzureOpenAI:ApiKey missing");
        var deployment = config["AzureOpenAI:EmbeddingDeployment"]
            ?? "text-embedding-3-large";

        var azureClient = new AzureOpenAIClient(new Uri(endpoint), new AzureKeyCredential(apiKey));
        _client = azureClient.GetEmbeddingClient(deployment);
    }

    public async Task<float[][]> EmbedBatchAsync(string[] texts) {
        var response = await _client.GenerateEmbeddingsAsync(texts);
        return response.Value.Select(e => e.ToFloats().ToArray()).ToArray();
    }

    public async Task<float[]> EmbedAsync(string text) {
        var response = await _client.GenerateEmbeddingAsync(text);
        return response.Value.ToFloats().ToArray();
    }
}
