// Scores the token ids made by make_items.py with llama.cpp (CPU).
// usage: score_gguf model.gguf items threads   prints R lines, see make_items.py
#include "llama.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<llama_token> ids(const std::string & s) {
    std::vector<llama_token> v; std::istringstream is(s); llama_token t;
    while (is >> t) v.push_back(t);
    return v;
}
static void put(const float * lg, int nv, llama_token tok) {
    int best = 0;
    for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
    double s = 0;
    for (int i = 0; i < nv; i++) s += exp((double) lg[i] - lg[best]);
    printf(" %.5f,%d", (double) lg[tok] - lg[best] - log(s), best);
}
static void add(llama_batch & b, llama_token t, int pos, int seq, bool out) {
    int i = b.n_tokens++;
    b.token[i] = t; b.pos[i] = pos; b.n_seq_id[i] = 1; b.seq_id[i][0] = seq; b.logits[i] = out;
}
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048; cp.n_batch = cp.n_ubatch = 1024; cp.n_seq_max = 6; cp.kv_unified = true; cp.swa_full = true;
    cp.n_threads = cp.n_threads_batch = atoi(argv[3]);
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 4;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_batch b = llama_batch_init(1024, 0, 1);
    auto mem = llama_get_memory(c);
    std::ifstream f(argv[2]); std::string line;
    while (std::getline(f, line)) {
        std::istringstream h(line); std::string tag, id; int nc, K; h >> tag >> id >> nc >> K;
        std::getline(f, line); auto ctx = ids(line);
        std::vector<std::vector<llama_token>> ch(K);
        for (auto & x : ch) { std::getline(f, line); x = ids(line); }
        llama_memory_clear(mem, true);
        b.n_tokens = 0;
        for (size_t i = 0; i < ctx.size(); i++) add(b, ctx[i], i, 0, i + 1 == ctx.size());
        if (llama_decode(c, b)) return 5;
        const float * lg = llama_get_logits_ith(c, b.n_tokens - 1);
        std::vector<float> first(lg, lg + nv);
        for (int k = 0; k < K; k++) {  // one choice at a time, like the QNM scorers
            llama_memory_seq_cp(mem, 0, k + 1, -1, -1);
            b.n_tokens = 0;
            for (size_t i = 0; i + 1 < ch[k].size(); i++) add(b, ch[k][i], ctx.size() + i, k + 1, true);
            if (b.n_tokens && llama_decode(c, b)) return 6;
            printf("R %s %d", id.c_str(), k);
            put(first.data(), nv, ch[k][0]);
            for (size_t i = 1; i < ch[k].size(); i++) put(llama_get_logits_ith(c, i - 1), nv, ch[k][i]);
            printf("\n");
        }
        fflush(stdout);
    }
    fprintf(stderr, "SCORE_OK\n");
}
