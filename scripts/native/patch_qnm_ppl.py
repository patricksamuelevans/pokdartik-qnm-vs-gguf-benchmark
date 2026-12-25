import sys
src, kind, out = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(src, 'r', encoding='utf-8', errors='replace').read()
if 'run_ppl_file_env' in text:
    open(out, 'w', encoding='utf-8').write(text)
    print('already patched')
    sys.exit(0)
reset = '''        memset(g_run.conv_state, 0,
               (size_t)g_cfg.n_layer * (size_t)g_cfg.n_embd *
               (size_t)(g_cfg.conv_kernel - 1) * sizeof(float));
''' if kind == 'lfm3' else '''        attention_rng_init(seed);
'''
func = r'''
/* Native-runtime perplexity probe (added for independent evaluation).
 * Uses the runtime's own tokenizer, KV cache, quantized weights, and attention. */
static int run_ppl_file_env(const char *path, int seed) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "ppl: cannot open %s\n", path); return 2; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 2; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); fprintf(stderr, "ppl: empty file\n"); return 2; }
    rewind(fp);
    char *buf = xmalloc((size_t)sz + 1);
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    IdVec ids;
    idvec_init(&ids);
    tokenize_text(buf, got, &ids);
    free(buf);
    int chunks = 4;
    const char *ce = getenv("QNM_PPL_CHUNKS");
    if (ce && *ce) chunks = atoi(ce);
    if (chunks < 1) chunks = 1;
    const int WIN = 512;
    double sum_nll = 0.0;
    long total_tok = 0;
    int windows = 0;
    double t0 = now_sec();
    for (int w = 0; w < chunks; w++) {
        long base = (long)w * WIN;
        if (base + WIN > (long)ids.n) break;
        int seq[513];
        int nseq = 1;
        seq[0] = g_cfg.bos;
        for (int j = 0; j < WIN; j++) seq[nseq++] = ids.v[base + j];
__RESET__
        double nll = 0.0;
        int cnt = 0;
        forward_token(seq[0], 0, 1);
        for (int i = 1; i < nseq; i++) {
            float mx = g_run.logits[0];
            for (int v = 1; v < g_cfg.n_vocab; v++)
                if (g_run.logits[v] > mx) mx = g_run.logits[v];
            double se = 0.0;
            for (int v = 0; v < g_cfg.n_vocab; v++)
                se += exp((double)(g_run.logits[v] - mx));
            double lse = (double)mx + log(se);
            nll += lse - (double)g_run.logits[seq[i]];
            cnt++;
            forward_token(seq[i], i, (i + 1 < nseq) ? 1 : 0);
        }
        double pplw = exp(nll / (double)cnt);
        printf("[ppl-window] %d tokens=%d nll=%.6f ppl=%.4f\n",
               w, cnt, nll / (double)cnt, pplw);
        fflush(stdout);
        sum_nll += nll;
        total_tok += cnt;
        windows++;
    }
    if (windows == 0 || total_tok == 0) {
        fprintf(stderr, "ppl: not enough tokens (%zu)\n", ids.n);
        return 3;
    }
    double mean_nll = sum_nll / (double)total_tok;
    double dt = now_sec() - t0;
    printf("[ppl] windows=%d tokens=%ld nll=%.6f ppl=%.4f seconds=%.2f\n",
           windows, total_tok, mean_nll, exp(mean_nll), dt);
    fflush(stdout);
    idvec_free(&ids);
    return 0;
}

'''.replace('__RESET__', reset.rstrip('\n'))
anchor = 'int main(int argc, char **argv) {'
if text.count(anchor) != 1:
    raise SystemExit('main anchor count!=1')
text = text.replace(anchor, func + anchor)
old = '''    g_system = args.system && *args.system ? xstrdup(args.system) : NULL;
    chat_reset();

    if (args.verbose || isatty(STDERR_FILENO)) print_info(&args);
'''
new = '''    g_system = args.system && *args.system ? xstrdup(args.system) : NULL;
    chat_reset();

    const char *ppl_file = getenv("QNM_PPL_FILE");
    if (ppl_file && *ppl_file) {
        return run_ppl_file_env(ppl_file, args.seed);
    }

    if (args.verbose || isatty(STDERR_FILENO)) print_info(&args);
'''
if text.count(old) != 1:
    raise SystemExit(f'hook anchor count={text.count(old)}')
text = text.replace(old, new)
open(out, 'w', encoding='utf-8').write(text)
print('patched', out, 'bytes', len(text))
