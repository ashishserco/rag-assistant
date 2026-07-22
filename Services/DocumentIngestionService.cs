using UglyToad.PdfPig;

namespace RagAssistant.Services;

public class DocumentIngestionService {
    private readonly ChunkingService _chunker;
    private readonly EmbeddingService _embeddings;
    private readonly SearchIndexService _index;

    public DocumentIngestionService(
        ChunkingService chunker,
        EmbeddingService embeddings,
        SearchIndexService index) {
        _chunker = chunker;
        _embeddings = embeddings;
        _index = index;
    }

    public async Task IngestAsync(string pdfPath) {
        if (!File.Exists(pdfPath)) {
            Console.WriteLine($"File not found: {pdfPath}");
            return;
        }

        Console.WriteLine($"Extracting text from {Path.GetFileName(pdfPath)}...");
        var text = ExtractText(pdfPath);

        Console.WriteLine("Chunking...");
        var chunks = _chunker.Chunk(text);
        Console.WriteLine($"Produced {chunks.Count} chunks.");

        await _index.EnsureIndexExistsAsync();

        Console.WriteLine("Embedding and indexing...");
        var docId = Path.GetFileNameWithoutExtension(pdfPath);
        var batches = chunks.Chunk(16); // batch embed for cost efficiency
        var globalIndex = 0;

        foreach (var batch in batches) {
            var vectors = await _embeddings.EmbedBatchAsync(batch.ToArray());
            var docs = batch.Select((content, i) => new IndexedChunk {
                Id = $"{docId}-{globalIndex + i}",
                Source = docId,
                Content = content,
                ContentVector = vectors[i]
            }).ToList();

            await _index.UploadAsync(docs);
            globalIndex += batch.Length;
            Console.WriteLine($"  Indexed {globalIndex}/{chunks.Count}");
        }

        Console.WriteLine("Ingestion complete.");
    }

    private static string ExtractText(string pdfPath) {
        using var pdf = PdfDocument.Open(pdfPath);
        var sb = new System.Text.StringBuilder();
        foreach (var page in pdf.GetPages()) {
            sb.AppendLine(page.Text);
            sb.AppendLine();
        }
        return sb.ToString();
    }
}
