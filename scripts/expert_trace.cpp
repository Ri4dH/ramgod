// expert_trace: log which experts each MoE layer picks for every token.
//
// Runs a text file through the model (prefill) and optionally generates more tokens greedily.
// It hooks llama.cpp's eval callback and reads the `ffn_moe_topk-<layer>` tensors.
//
// Outputs:
//   <out>.csv        phase,token,token_id,layer,e0..e{k-1}   (one row per token per layer)
//   <out>.meta.json  expert counts and per-layer expert byte sizes / file offsets (from the GGUF)
//
// Build: see build_expert_trace.sh. Usage:
//   expert_trace -m model.gguf -f text.txt -o out [-n 1024] [-g 0] [-b 256] [-ngl 0] [-t threads]

#include "llama.h"
#include "gguf.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

struct Args {
    std::string model, text, out;
    int max_tokens = 1024, gen = 0, batch = 256, ngl = 0, threads = 0;
};

struct Trace {
    int n_layer = 0, k = 0;
    int base = 0;               // index of the first token of the batch being decoded
    int n_batch_tokens = 0;     // tokens in that batch
    std::vector<int32_t> experts;   // [token][layer][k]
    std::vector<uint8_t> seen;      // [token][layer] = 1 once recorded
    std::set<std::string> moe_names;
    long captured = 0, mismatched = 0;
};

static void usage() {
    fprintf(stderr, "usage: expert_trace -m MODEL -f TEXT -o OUT [-n MAX_TOKENS] [-g GEN] [-b BATCH] [-ngl N] [-t THREADS]\n");
    exit(2);
}

static Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string s = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (s == "-m") a.model = next();
        else if (s == "-f") a.text = next();
        else if (s == "-o") a.out = next();
        else if (s == "-n") a.max_tokens = atoi(next());
        else if (s == "-g") a.gen = atoi(next());
        else if (s == "-b") a.batch = atoi(next());
        else if (s == "-ngl") a.ngl = atoi(next());
        else if (s == "-t") a.threads = atoi(next());
        else usage();
    }
    if (a.model.empty() || a.text.empty() || a.out.empty() || a.max_tokens < 1 || a.batch < 1) usage();
    return a;
}

static bool eval_cb(ggml_tensor * t, bool ask, void * ud) {
    auto * tr = (Trace *) ud;
    const char * name = ggml_get_name(t);
    const bool want = strncmp(name, "ffn_moe_topk-", 13) == 0;
    if (ask) {
        if (!want && strstr(name, "moe")) tr->moe_names.insert(name);
        return want;
    }
    if (!want) return true;
    const int layer = atoi(name + 13);
    const int64_t k = t->ne[0], n = t->ne[1];
    if (t->type != GGML_TYPE_I32 || k != tr->k || layer < 0 || layer >= tr->n_layer || n != tr->n_batch_tokens) {
        tr->mismatched++;
        return true;
    }
    std::vector<uint8_t> buf(ggml_nbytes(t));
    if (ggml_backend_buffer_is_host(t->buffer)) memcpy(buf.data(), t->data, buf.size());
    else ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
    for (int64_t j = 0; j < n; j++) {
        const size_t tok = tr->base + j;
        for (int64_t i = 0; i < k; i++) {
            int32_t v;
            memcpy(&v, buf.data() + i * t->nb[0] + j * t->nb[1], sizeof v);
            tr->experts[(tok * tr->n_layer + layer) * k + i] = v;
        }
        tr->seen[tok * tr->n_layer + layer] = 1;
    }
    tr->captured++;
    return true;
}

static int meta_int(const llama_model * m, const std::string & key) {
    char buf[128];
    if (llama_model_meta_val_str(m, key.c_str(), buf, sizeof buf) < 0) return -1;
    return atoi(buf);
}

// Per-layer expert tensor sizes and file offsets, straight from the GGUF header.
static std::string gguf_meta(const std::string & path, int n_layer, int n_expert, int k) {
    gguf_init_params p = { /*no_alloc*/ true, /*ctx*/ nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), p);
    if (!g) return "{}";
    const size_t data_off = gguf_get_data_offset(g);
    std::vector<size_t> layer_bytes(n_layer, 0);
    size_t total = 0, expert_total = 0, embd = 0;
    std::ostringstream tensors;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); i++) {
        const std::string name = gguf_get_tensor_name(g, i);
        const size_t sz = gguf_get_tensor_size(g, i);
        total += sz;
        if (name == "token_embd.weight") embd = sz;
        int layer = -1;
        if (name.find("_exps.") != std::string::npos && sscanf(name.c_str(), "blk.%d.", &layer) == 1 &&
            layer >= 0 && layer < n_layer) {
            layer_bytes[layer] += sz;
            expert_total += sz;
            tensors << (tensors.tellp() > 0 ? ",\n    " : "    ")
                    << "{\"name\": \"" << name << "\", \"layer\": " << layer
                    << ", \"offset\": " << data_off + gguf_get_tensor_offset(g, i) << ", \"bytes\": " << sz << "}";
        }
    }
    gguf_free(g);
    std::ostringstream o;
    o << "{\n  \"model\": \"" << path << "\",\n  \"n_layer\": " << n_layer << ",\n  \"n_expert\": " << n_expert
      << ",\n  \"n_expert_used\": " << k << ",\n  \"total_bytes\": " << total
      << ",\n  \"expert_bytes\": " << expert_total << ",\n  \"token_embd_bytes\": " << embd
      << ",\n  \"other_bytes\": " << total - expert_total - embd << ",\n  \"expert_bytes_per_layer\": [";
    for (int l = 0; l < n_layer; l++) o << (l ? ", " : "") << layer_bytes[l];
    o << "],\n  \"expert_tensors\": [\n" << tensors.str() << "\n  ]\n}\n";
    return o.str();
}

static bool decode(llama_context * ctx, Trace & tr, const std::vector<llama_token> & toks, int start, int n) {
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int j = 0; j < n; j++) {
        b.token[j] = toks[start + j];
        b.pos[j] = start + j;
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = 0;
        b.logits[j] = 1;   // keep every row in the last layer, so its MoE sees all tokens
    }
    b.n_tokens = n;
    tr.base = start;
    tr.n_batch_tokens = n;
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) fprintf(stderr, "llama_decode failed (%d) at token %d\n", rc, start);
    return rc == 0;
}

int main(int argc, char ** argv) {
    const Args a = parse(argc, argv);
    std::ifstream in(a.text);
    if (!in) { fprintf(stderr, "cannot read %s\n", a.text.c_str()); return 1; }
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;   // same as --repack 0: stream weights from the mmapped file, don't copy them
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load %s\n", a.model.c_str()); return 1; }

    char arch[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof arch);
    Trace tr;
    tr.n_layer = llama_model_n_layer(model);
    tr.k = meta_int(model, std::string(arch) + ".expert_used_count");
    const int n_expert = meta_int(model, std::string(arch) + ".expert_count");
    if (tr.k <= 0 || n_expert <= 0) { fprintf(stderr, "%s is not a MoE model\n", a.model.c_str()); return 1; }
    printf("arch %s, %d layers, %d experts, top-%d\n", arch, tr.n_layer, n_expert, tr.k);

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> toks(text.size() + 16);
    int nt = llama_tokenize(vocab, text.data(), (int) text.size(), toks.data(), (int) toks.size(), true, false);
    if (nt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(std::min(nt, a.max_tokens));
    const int n_prompt = (int) toks.size();
    const int n_total = n_prompt + a.gen;
    tr.experts.assign((size_t) n_total * tr.n_layer * tr.k, -1);
    tr.seen.assign((size_t) n_total * tr.n_layer, 0);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_total + 16;
    cp.n_batch = cp.n_ubatch = a.batch;   // one ubatch per decode call, so token indices line up
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &tr;
    if (a.threads > 0) cp.n_threads = cp.n_threads_batch = a.threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }

    const int64_t t0 = llama_time_us();
    for (int s = 0; s < n_prompt; s += a.batch) {
        const int n = std::min(a.batch, n_prompt - s);
        if (!decode(ctx, tr, toks, s, n)) return 1;
        printf("  prefill %d/%d tokens, %.1f s\n", s + n, n_prompt, (llama_time_us() - t0) / 1e6);
        fflush(stdout);
    }
    const int64_t t1 = llama_time_us();

    int n_gen = 0;
    llama_sampler * smpl = llama_sampler_init_greedy();
    for (; n_gen < a.gen; n_gen++) {
        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;
        toks.push_back(id);
        if (!decode(ctx, tr, toks, n_prompt + n_gen, 1)) return 1;
        if ((n_gen + 1) % 8 == 0) { printf("  generated %d/%d\n", n_gen + 1, a.gen); fflush(stdout); }
    }
    const int64_t t2 = llama_time_us();
    llama_sampler_free(smpl);

    if (tr.captured == 0) {
        fprintf(stderr, "no ffn_moe_topk tensors captured. MoE-related node names seen:\n");
        for (auto & s : tr.moe_names) fprintf(stderr, "  %s\n", s.c_str());
        return 1;
    }

    const int n_done = n_prompt + n_gen;
    long missing = 0;
    FILE * f = fopen((a.out + ".csv").c_str(), "w");
    if (!f) { fprintf(stderr, "cannot write %s.csv\n", a.out.c_str()); return 1; }
    fprintf(f, "phase,token,token_id,layer");
    for (int i = 0; i < tr.k; i++) fprintf(f, ",e%d", i);
    fprintf(f, "\n");
    for (int tok = 0; tok < n_done; tok++) {
        for (int l = 0; l < tr.n_layer; l++) {
            if (!tr.seen[(size_t) tok * tr.n_layer + l]) { missing++; continue; }
            fprintf(f, "%s,%d,%d,%d", tok < n_prompt ? "prefill" : "gen", tok, toks[tok], l);
            for (int i = 0; i < tr.k; i++) fprintf(f, ",%d", tr.experts[((size_t) tok * tr.n_layer + l) * tr.k + i]);
            fprintf(f, "\n");
        }
    }
    fclose(f);
    std::ofstream(a.out + ".meta.json") << gguf_meta(a.model, tr.n_layer, n_expert, tr.k);

    printf("prefill: %d tokens in %.1f s (%.2f tok/s)\n", n_prompt, (t1 - t0) / 1e6, n_prompt / ((t1 - t0) / 1e6));
    if (n_gen) printf("generate: %d tokens in %.1f s (%.2f tok/s)\n", n_gen, (t2 - t1) / 1e6, n_gen / ((t2 - t1) / 1e6));
    printf("captured %ld layer-batches, %ld mismatched, %ld token-layers missing\n", tr.captured, tr.mismatched, missing);
    printf("wrote %s.csv and %s.meta.json\n", a.out.c_str(), a.out.c_str());

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return missing ? 1 : 0;
}
