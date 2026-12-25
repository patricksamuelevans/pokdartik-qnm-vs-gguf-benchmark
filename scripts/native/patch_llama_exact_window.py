import os
from pathlib import Path

ROOT = Path(os.environ.get('QNM_EVAL_ROOT', str(Path(__file__).resolve().parents[2])))
LLAMA_DIR = Path(os.environ.get('LLAMA_CPP_DIR', str(ROOT / 'llama.cpp')))
p = str(LLAMA_DIR / 'tools/perplexity/perplexity.cpp')
t = open(p, encoding='utf-8').read()

MARKER = 'static results_perplexity perplexity(llama_context * ctx, const common_params & params, const int32_t n_ctx) {'


def patch_full_window(text):
    start = text.index(MARKER)
    end = text.find('\nstatic ', start + len(MARKER))
    if end == -1:
        raise AssertionError('could not find next top-level static after perplexity()')
    seg = text[start:end]
    old_first = 'const int first = n_ctx/2;'
    new_first = 'const int first = 0; // eval patch: score full window from token 1'
    if old_first not in seg:
        if new_first in seg:
            return text, False
        raise AssertionError(('first', seg.count(old_first)))
    assert seg.count(old_first) == 1, ('first', seg.count(old_first))
    seg = seg.replace(old_first, new_first)
    return text[:start] + seg + text[end:], True


if 'eval patch: force per-window BOS' in t:
    t2, changed = patch_full_window(t)
    if changed:
        open(p, 'w', encoding='utf-8').write(t2)
        print('patched full-window score on existing exact-window source')
    else:
        print('already patched')
    raise SystemExit(0)

# 1. Force BOS in active perplexity path
old = '''    const bool add_bos = llama_vocab_get_add_bos(vocab);
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    std::ofstream logits_stream;'''
new = '''    const bool add_bos = llama_vocab_bos(vocab) >= 0; // eval patch: force per-window BOS
    GGML_ASSERT(!llama_vocab_get_add_eos(vocab));

    std::ofstream logits_stream;'''
assert t.count(old) == 1, ('add_bos', t.count(old))
t = t.replace(old, new)

# 2. Ensure BOS at front of token stream
old = '''    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);

    auto tim2 = std::chrono::high_resolution_clock::now();'''
new = '''    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, true);
    // eval patch: prepend BOS when tokenizer metadata does not add it
    if (add_bos && (tokens.empty() || tokens.front() != llama_vocab_bos(vocab))) {
        tokens.insert(tokens.begin(), llama_vocab_bos(vocab));
    }

    auto tim2 = std::chrono::high_resolution_clock::now();'''
assert t.count(old) == 1, ('tokens', t.count(old))
t = t.replace(old, new)

# 3. Chunk count for stride (n_ctx - 1), window n_ctx
old = '''    const int n_chunk_max = tokens.size() / n_ctx;

    const int n_chunk = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);
    const int n_batch = params.n_batch;

    const int n_vocab = llama_vocab_n_tokens(vocab);

    int count = 0;
    double nll = 0.0;
    double nll2 = 0.0;'''
new = '''    const int n_chunk_max = 1 + (int)((tokens.size() - n_ctx) / (n_ctx - 1)); // eval patch: 512 stride, 513 window

    const int n_chunk = params.n_chunks < 0 ? n_chunk_max : std::min(params.n_chunks, n_chunk_max);
    const int n_batch = params.n_batch;

    const int n_vocab = llama_vocab_n_tokens(vocab);

    int count = 0;
    double nll = 0.0;
    double nll2 = 0.0;'''
assert t.count(old) == 1, ('nchunk', t.count(old))
t = t.replace(old, new)

# 4. Start stride n_ctx - 1 in active perplexity loop only
start_i = t.index(MARKER)
next_i = t.find('\nstatic ', start_i + len(MARKER))
if next_i == -1:
    raise AssertionError('could not find next top-level static after perplexity()')
seg = t[start_i:next_i]
old = '''        const int start =     i * n_ctx;
        const int end   = start + n_ctx;'''
new = '''        const int start =     i * (n_ctx - 1); // eval patch: stride 512 for 513-token window
        const int end   = start + n_ctx;'''
assert seg.count(old) == 1, ('start', seg.count(old), seg[:200])
seg = seg.replace(old, new)
t = t[:start_i] + seg + t[next_i:]

# 5. Score all 512 tokens after BOS inside perplexity() only.
# Stock llama.cpp starts scoring at n_ctx/2 in both perplexity() and kl_divergence();
# only the perplexity() occurrence should change.
t, changed = patch_full_window(t)
assert changed, 'perplexity() first-window marker was not found'

open(p, 'w', encoding='utf-8').write(t)
print('patched exact window')
