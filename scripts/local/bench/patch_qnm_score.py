#!/usr/bin/env python3
"""Adds a scoring hook to PokDarTIK's LFM3 C runtime. Weights, kernels and forward pass are untouched.

usage: patch_qnm_score.py <src_dir> <out_dir>     writes qnm_chat_score.c
Run the binary with QNM_SCORE_ITEMS=<items> to print R lines (see make_items.py).

The runtime has no way to print token scores, so the hook only reads its logits. qnm_runtime.c (all the math)
is compiled unchanged.
"""
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def once(t, a, b):
    if t.count(a) != 1:
        raise SystemExit(f"anchor found {t.count(a)}x: {a[:60]}")
    return t.replace(a, b)


HOOK = r'''
static void score_put(const float *lg, int tok) {
    int best = 0;
    for (int v = 1; v < g_cfg.n_vocab; v++) if (lg[v] > lg[best]) best = v;
    double s = 0.0;
    for (int v = 0; v < g_cfg.n_vocab; v++) s += exp((double)lg[v] - (double)lg[best]);
    printf(" %.5f,%d", (double)lg[tok] - (double)lg[best] - log(s), best);
}
static int score_ids(FILE *f, int *v, int max) {
    int n = 0, c;
    while ((c = fgetc(f)) != EOF && c != '\n') {
        if (c == ' ') continue;
        ungetc(c, f);
        if (n >= max || fscanf(f, "%d", &v[n++]) != 1) { fprintf(stderr, "score: bad line\n"); exit(2); }
    }
    return n;
}
static int run_score_env(const char *path) {
    static int ctx[4096], ch[8][4096];
    int nch[8], nc, K;
    char id[64];
    size_t nst = (size_t)g_cfg.n_layer * (size_t)g_cfg.n_embd * (size_t)(g_cfg.conv_kernel - 1);
    float *st = xmalloc(nst * sizeof(float)), *lg = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "score: cannot open items\n"); return 2; }
    while (fscanf(f, "I %63s %d %d ", id, &nc, &K) == 3) {
        nc = score_ids(f, ctx, 4096);
        for (int k = 0; k < K; k++) nch[k] = score_ids(f, ch[k], 4096);
        state_reset_conv();
        for (int i = 0; i < nc; i++) forward_token(ctx[i], i, i + 1 == nc);
        memcpy(st, g_run.conv_state, nst * sizeof(float));
        memcpy(lg, g_run.logits, (size_t)g_cfg.n_vocab * sizeof(float));
        for (int k = 0; k < K; k++) {
            memcpy(g_run.conv_state, st, nst * sizeof(float));
            printf("R %s %d", id, k);
            score_put(lg, ch[k][0]);
            for (int i = 1; i < nch[k]; i++) {
                forward_token(ch[k][i - 1], nc + i - 1, 1);
                score_put(g_run.logits, ch[k][i]);
            }
            printf("\n");
        }
        fflush(stdout);
    }
    fprintf(stderr, "SCORE_OK\n");
    return 0;
}

'''
t = (src / "qnm_chat.c").read_text(encoding="utf-8", errors="replace")
t = once(t, "int main(int argc, char **argv) {", HOOK + "int main(int argc, char **argv) {")
a = "    chat_reset();\n\n    if (args.verbose || isatty(STDERR_FILENO)) print_info(&args);\n"
t = once(t, a, '    chat_reset();\n\n    if (getenv("QNM_SCORE_ITEMS")) return run_score_env(getenv("QNM_SCORE_ITEMS"));\n' + a.split("\n\n")[1])
(out / "qnm_chat_score.c").write_text(t, encoding="utf-8")

print("patched")
