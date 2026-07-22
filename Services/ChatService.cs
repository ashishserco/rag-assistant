using Azure;
using Azure.AI.OpenAI;
using Microsoft.Extensions.Configuration;
using OpenAI.Chat;
using System.Text;

namespace RagAssistant.Services;

public class ChatService {
    private readonly ChatClient _client;
    private readonly RetrievalService _retrieval;

    private const string SystemPrompt = """
        You are a precise enterprise knowledge assistant.

        Rules:
        1. Answer ONLY using the provided context. If the context does not contain the answer, say "I don't have that information in my knowledge base."
        2. Cite sources by their [chunk-id] tag at the end of any sentence drawn from them.
        3. If the user asks something off-topic, briefly redirect.
        4. Be concise. No filler.
        """;

    public ChatService(IConfiguration config, RetrievalService retrieval) {
        _retrieval = retrieval;

        var endpoint = config["AzureOpenAI:Endpoint"]
            ?? throw new InvalidOperationException("AzureOpenAI:Endpoint missing");
        var apiKey = config["AzureOpenAI:ApiKey"]
            ?? throw new InvalidOperationException("AzureOpenAI:ApiKey missing");
        var deployment = config["AzureOpenAI:ChatDeployment"] ?? "gpt-4o";

        var azureClient = new AzureOpenAIClient(new Uri(endpoint), new AzureKeyCredential(apiKey));
        _client = azureClient.GetChatClient(deployment);
    }

    public async Task<string> AskAsync(string question) {
        var chunks = await _retrieval.RetrieveAsync(question, topK: 5);

        if (chunks.Count == 0) {
            return "No content has been indexed yet. Use 'ingest <pdfPath>' first.";
        }

        var context = BuildContext(chunks);

        var messages = new List<ChatMessage> {
            new SystemChatMessage(SystemPrompt),
            new UserChatMessage($"""
                Context:
                {context}

                Question: {question}
                """)
        };

        var options = new ChatCompletionOptions {
            Temperature = 0.1f,
            MaxOutputTokenCount = 800
        };

        var response = await _client.CompleteChatAsync(messages, options);
        return response.Value.Content[0].Text;
    }

    private static string BuildContext(List<RetrievedChunk> chunks) {
        var sb = new StringBuilder();
        foreach (var c in chunks) {
            sb.AppendLine($"[{c.Id}] (source: {c.Source}, rerank: {c.RerankerScore:F2})");
            sb.AppendLine(c.Content);
            sb.AppendLine();
        }
        return sb.ToString();
    }
}
