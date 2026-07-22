using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using RagAssistant.Services;

var config = new ConfigurationBuilder()
    .SetBasePath(Directory.GetCurrentDirectory())
    .AddJsonFile("appsettings.json", optional: false)
    .AddUserSecrets<Program>(optional: true)
    .AddEnvironmentVariables()
    .Build();

var services = new ServiceCollection();
services.AddSingleton<IConfiguration>(config);
services.AddSingleton<DocumentIngestionService>();
services.AddSingleton<ChunkingService>();
services.AddSingleton<EmbeddingService>();
services.AddSingleton<SearchIndexService>();
services.AddSingleton<RetrievalService>();
services.AddSingleton<ChatService>();

var sp = services.BuildServiceProvider();

Console.WriteLine("=== .NET 8 RAG Assistant ===");
Console.WriteLine("Commands: ingest <pdfPath> | ask <question> | exit");
Console.WriteLine();

var ingestion = sp.GetRequiredService<DocumentIngestionService>();
var chat = sp.GetRequiredService<ChatService>();

while (true) {
    Console.Write("> ");
    var line = Console.ReadLine();
    if (string.IsNullOrWhiteSpace(line)) {
        continue;
    }

    if (line.Equals("exit", StringComparison.OrdinalIgnoreCase)) {
        break;
    }

    try {
        if (line.StartsWith("ingest ", StringComparison.OrdinalIgnoreCase)) {
            var path = line.Substring("ingest ".Length).Trim();
            await ingestion.IngestAsync(path);
        } else if (line.StartsWith("ask ", StringComparison.OrdinalIgnoreCase)) {
            var question = line.Substring("ask ".Length).Trim();
            var answer = await chat.AskAsync(question);
            Console.WriteLine();
            Console.WriteLine(answer);
            Console.WriteLine();
        } else {
            Console.WriteLine("Unknown command. Use: ingest <pdfPath> | ask <question> | exit");
        }
    } catch (Exception ex) {
        Console.WriteLine($"Error: {ex.Message}");
    }
}
