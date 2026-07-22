using Microsoft.ML.Tokenizers;

namespace RagAssistant.Services;

/// <summary>
/// Recursive token-based chunker. Splits on paragraph boundaries first,
/// then sentences, then words — preserves semantic units while staying
/// within a target token budget. Adds configurable overlap between chunks
/// to preserve cross-boundary context.
/// </summary>
public class ChunkingService {
    private readonly Tokenizer _tokenizer;
    private const int TargetTokens = 512;
    private const int OverlapTokens = 75; // ~15% overlap

    private static readonly string[] Separators = { "\n\n", "\n", ". ", " " };

    public ChunkingService() {
        _tokenizer = TiktokenTokenizer.CreateForModel("gpt-4o");
    }

    public List<string> Chunk(string text) {
        var chunks = new List<string>();
        SplitRecursive(text, 0, chunks);
        return AddOverlap(chunks);
    }

    private void SplitRecursive(string text, int separatorIndex, List<string> output) {
        var tokenCount = _tokenizer.CountTokens(text);

        if (tokenCount <= TargetTokens) {
            if (!string.IsNullOrWhiteSpace(text)) {
                output.Add(text.Trim());
            }
            return;
        }

        if (separatorIndex >= Separators.Length) {
            // Final fallback: hard split by token count
            HardSplit(text, output);
            return;
        }

        var sep = Separators[separatorIndex];
        var parts = text.Split(sep, StringSplitOptions.RemoveEmptyEntries);

        var buffer = new List<string>();
        var bufferTokens = 0;

        foreach (var part in parts) {
            var partTokens = _tokenizer.CountTokens(part);

            if (bufferTokens + partTokens > TargetTokens && buffer.Count > 0) {
                output.Add(string.Join(sep, buffer).Trim());
                buffer.Clear();
                bufferTokens = 0;
            }

            if (partTokens > TargetTokens) {
                SplitRecursive(part, separatorIndex + 1, output);
            } else {
                buffer.Add(part);
                bufferTokens += partTokens;
            }
        }

        if (buffer.Count > 0) {
            output.Add(string.Join(sep, buffer).Trim());
        }
    }

    private void HardSplit(string text, List<string> output) {
        var tokens = _tokenizer.EncodeToIds(text).ToList();
        for (int i = 0; i < tokens.Count; i += TargetTokens) {
            var slice = tokens.Skip(i).Take(TargetTokens).ToList();
            output.Add(_tokenizer.Decode(slice));
        }
    }

    private List<string> AddOverlap(List<string> chunks) {
        if (chunks.Count <= 1) {
            return chunks;
        }

        var result = new List<string> { chunks[0] };

        for (int i = 1; i < chunks.Count; i++) {
            var prevTokens = _tokenizer.EncodeToIds(chunks[i - 1]).ToList();
            var overlapSlice = prevTokens.Skip(Math.Max(0, prevTokens.Count - OverlapTokens)).ToList();
            var overlap = _tokenizer.Decode(overlapSlice);
            result.Add(overlap + " " + chunks[i]);
        }

        return result;
    }
}
