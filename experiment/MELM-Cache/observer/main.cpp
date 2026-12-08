#include "core.hpp"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>

namespace {
using melm::require;
using Time = std::chrono::steady_clock;
const auto origin = Time::now();
std::int64_t clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Time::now() - origin).count();
}

using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;

Gguf header(const std::string & path) {
    Gguf result(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    require(bool(result), "cannot read GGUF header");
    return result;
}

int metadata_u32(const gguf_context * ctx, const char * name) {
    const auto key = gguf_find_key(ctx, name);
    require(key >= 0 && gguf_get_kv_type(ctx, key) == GGUF_TYPE_UINT32,
            std::string("invalid checkpoint field ") + name);
    const auto value = gguf_get_val_u32(ctx, key);
    require(value <= INT32_MAX, "checkpoint field out of range");
    return int(value);
}

std::vector<std::uint64_t> metadata_array(const gguf_context * ctx, const char * name) {
    const auto key = gguf_find_key(ctx, name);
    require(key >= 0 && gguf_get_kv_type(ctx, key) == GGUF_TYPE_ARRAY &&
                gguf_get_arr_type(ctx, key) == GGUF_TYPE_UINT64 &&
                gguf_get_arr_n(ctx, key) <= 16, std::string("invalid PLE field ") + name);
    const auto count = gguf_get_arr_n(ctx, key);
    const auto * data = static_cast<const std::uint64_t *>(gguf_get_arr_data(ctx, key));
    return {data, data + count};
}

struct ModelShape {
    std::set<int> routed;
    int layers;
    int experts;
    int top_k;
    const char * weights;
    melm::PleHash hash;
};

ModelShape inventory(const std::string & path) {
    constexpr std::string_view first = "-00001-of-00002.gguf";
    require(path.ends_with(first), "expected shard 1 of the pinned two-shard GGUF");
    const auto a = header(path);
    const auto b = header(path.substr(0, path.size() - first.size()) + "-00002-of-00002.gguf");
    const auto arch = gguf_find_key(a.get(), "general.architecture");
    require(arch >= 0 && gguf_get_kv_type(a.get(), arch) == GGUF_TYPE_STRING &&
                std::string_view(gguf_get_val_str(a.get(), arch)) == "qwen4exp",
            "unsupported checkpoint architecture");
    const auto scale_key = gguf_find_key(a.get(), "qwen4exp.expert_weights_scale");
    require(scale_key < 0 || gguf_get_kv_type(a.get(), scale_key) == GGUF_TYPE_FLOAT32,
            "unsupported expert scale type");
    const float scale = scale_key < 0 ? 0 : gguf_get_val_f32(a.get(), scale_key);
    const int layers = metadata_u32(a.get(), "qwen4exp.block_count") -
        metadata_u32(a.get(), "qwen4exp.nextn_predict_layers");
    ModelShape shape{
        {}, layers, metadata_u32(a.get(), "qwen4exp.expert_count"),
        metadata_u32(a.get(), "qwen4exp.expert_used_count"),
        scale != 0 && scale != 1 ? "ffn_moe_weights_scaled-" : "ffn_moe_weights_norm-",
        {metadata_u32(a.get(), "qwen4exp.ple.eos_token_id"),
         metadata_array(a.get(), "qwen4exp.ple.layer_multipliers"),
         metadata_array(a.get(), "qwen4exp.ple.head_offsets"),
         metadata_array(a.get(), "qwen4exp.ple.head_vocab_sizes")},
    };
    require(layers == 40 && shape.experts == 256 && shape.top_k == 8 &&
                metadata_u32(a.get(), "qwen4exp.ple.ngram_size") == 3 &&
                metadata_u32(a.get(), "qwen4exp.ple.heads_per_ngram") == 8,
            "unsupported Qwen4 checkpoint geometry");
    for (int layer = 0; layer < layers; ++layer) {
        const std::string name = "blk." + std::to_string(layer) + ".ffn_gate_inp.weight";
        const bool in_a = gguf_find_tensor(a.get(), name.c_str()) >= 0;
        const bool in_b = gguf_find_tensor(b.get(), name.c_str()) >= 0;
        require(!(in_a && in_b), "duplicate router tensor across shards");
        if (in_a || in_b) {
            shape.routed.insert(layer);
        }
    }
    require(!shape.routed.empty() && shape.routed.contains(layers - 1), "invalid routed layer inventory");
    return shape;
}

std::optional<int> layer_from(std::string_view name, std::string_view prefix) {
    if (!name.starts_with(prefix)) {
        return std::nullopt;
    }
    name.remove_prefix(prefix.size());
    int value = -1;
    const auto result = std::from_chars(name.data(), name.data() + name.size(), value);
    require(result.ec == std::errc{} && result.ptr == name.data() + name.size() && value >= 0,
            "invalid named layer");
    return value;
}

template<class T>
std::vector<T> read_span(const ggml_tensor * tensor, std::size_t offset, std::size_t count) {
    require(count > 0 && offset <= ggml_nbytes(tensor) &&
                count <= (ggml_nbytes(tensor) - offset) / sizeof(T),
            "tensor read exceeds logical storage");
    std::vector<T> values(count);
    ggml_backend_tensor_get(tensor, values.data(), offset, count * sizeof(T));
    return values;
}

struct RouteLayer {
    std::vector<std::vector<int32_t>> ids;
    std::vector<std::vector<float>> weights;
};

struct Capture {
    const ModelShape & shape;
    const std::vector<int> & input;
    std::size_t prefill;
    melm::Writer & out;
    bool features;
    std::string request;
    const melm::Call * call = nullptr;
    std::size_t call_id = 0;
    std::map<std::string, std::int64_t> asks;
    std::map<int, RouteLayer> routed;
    std::map<std::string, std::set<std::size_t>> sampled;
    std::string problem;

    bool interested(std::string_view name) const {
        return name.starts_with("ffn_moe_topk-") || name.starts_with(shape.weights) ||
            (features && (name == "ple_embd" || name == "ple_gated_value-1" || name == "l_last-0" ||
                          name.starts_with("ffn_moe_out-")));
    }

    std::ostringstream event(std::string_view kind) const {
        std::ostringstream row;
        row << std::setprecision(9) << "{\"kind\":\"" << kind << "\",\"request\":\"" << request
            << "\",\"call\":" << call_id << ",\"phase\":\""
            << (call->prefill ? "prefill" : "decode") << "\"";
        return row;
    }

    void routes(const ggml_tensor * tensor, int layer, bool ids, std::int64_t ready_ns) {
        require(shape.routed.contains(layer), "observed router outside the trunk inventory");
        const auto indices = melm::executed_indices(*call, layer == shape.layers - 1);
        const auto n = int64_t(indices.size());
        const bool flat = tensor->ne[0] == shape.top_k && tensor->ne[1] == n && tensor->ne[2] == 1;
        const bool scaled = !ids && tensor->ne[0] == 1 && tensor->ne[1] == shape.top_k && tensor->ne[2] == n;
        const auto stride = flat ? tensor->nb[1] : tensor->nb[2];
        require((flat || scaled) && tensor->ne[3] == 1 &&
                    (flat ? tensor->nb[0] : tensor->nb[1]) == sizeof(int32_t) &&
                    (ids ? tensor->type == GGML_TYPE_I32 : tensor->type == GGML_TYPE_F32),
                "route tensor shape or storage does not match the executed-row ledger");
        RouteLayer & result = routed[layer];
        require(ids ? result.ids.empty() : result.weights.empty(), "duplicate route tensor observation");
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto row = event(ids ? "native_ids" : "mixture_weights");
            row << ",\"layer\":" << layer << ",\"position\":" << call->rows[indices[i]].position
                << ",\"row_index\":" << i << ",\"completed_ns\":" << ready_ns << ",\"values\":";
            if (ids) {
                auto values = read_span<int32_t>(tensor, i * stride, shape.top_k);
                melm::validate_ids(values, shape.top_k, shape.experts);
                melm::json_array(row, values);
                result.ids.push_back(std::move(values));
            } else {
                auto values = read_span<float>(tensor, i * stride, shape.top_k);
                require(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                        "nonfinite mixture weight");
                melm::json_array(row, values);
                result.weights.push_back(std::move(values));
            }
            row << ",\"readback_ns\":" << clock_ns() << '}';
            out.line(row.str());
        }
    }

    const ggml_tensor * ple_indices(const ggml_tensor * tensor) const {
        for (int depth = 0; tensor && depth < 5; ++depth) {
            if (tensor->op == GGML_OP_GET_ROWS) {
                return tensor->src[1];
            }
            require(tensor->op == GGML_OP_VIEW || tensor->op == GGML_OP_RESHAPE ||
                        tensor->op == GGML_OP_SCALE, "unverified PLE gather graph");
            tensor = tensor->src[0];
        }
        throw std::runtime_error("PLE gather indices unavailable");
    }

    void feature_values(const ggml_tensor * tensor, const std::string & name, std::int64_t ready_ns) {
        const auto n = int64_t(call->rows.size());
        const bool raw = name == "ple_embd";
        const bool flat = raw && tensor->ne[0] == 2048 && tensor->ne[1] == n &&
            tensor->ne[2] == 1 && tensor->ne[3] == 1;
        const bool contextual = !raw && tensor->ne[0] == 2048 && tensor->ne[1] == 4 &&
            tensor->ne[2] == n && tensor->ne[3] == 1;
        require((flat || contextual) && tensor->type == GGML_TYPE_F32 &&
                    tensor->nb[0] == sizeof(float) && (flat || tensor->nb[1] == 2048 * sizeof(float)),
                "unverified dense feature shape or layout");
        const auto * buckets = raw ? ple_indices(tensor) : nullptr;
        if (buckets) {
            require(buckets->type == GGML_TYPE_I32 && buckets->ne[0] == n * 16 &&
                        buckets->ne[1] == 1 && buckets->nb[0] == sizeof(int32_t),
                    "unverified PLE index tensor layout");
        }
        for (std::size_t i = 0; i < call->rows.size(); ++i) {
            const auto pos = call->rows[i].position;
            if (!melm::dense_position(pos, prefill)) {
                continue;
            }
            require(sampled[name].insert(pos).second, "duplicate dense feature observation");
            const auto values = read_span<float>(tensor, i * (flat ? tensor->nb[1] : tensor->nb[2]),
                                                 flat ? 2048 : 8192);
            require(std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }),
                    "nonfinite feature");
            auto row = event("feature");
            row << ",\"node\":\"" << name << "\",\"position\":" << pos
                << ",\"completed_ns\":" << ready_ns << ",\"values\":";
            melm::json_array(row, values);
            if (buckets) {
                const auto ids = read_span<int32_t>(buckets, i * 16 * sizeof(int32_t), 16);
                require(ids == shape.hash.rows(input, pos), "native PLE buckets disagree with token ledger");
                row << ",\"verified_bucket_ids\":";
                melm::json_array(row, ids);
            }
            row << ",\"readback_ns\":" << clock_ns() << ",\"transfer_deadline\":null}";
            out.line(row.str());
        }
    }

    static bool callback(ggml_tensor * tensor, bool ask, void * data) noexcept {
        auto & state = *static_cast<Capture *>(data);
        try {
            if (state.call == nullptr || !state.problem.empty()) {
                return false;
            }
            const std::string name = ggml_get_name(tensor);
            if (!state.interested(name)) {
                return false;
            }
            if (ask) {
                state.asks[name] = clock_ns();
                return true;
            }
            const auto completed = clock_ns();
            auto node = state.event("node");
            node << ",\"name\":\"" << name << "\",\"ask_ns\":" << state.asks.at(name)
                 << ",\"completed_ns\":" << completed << ",\"ne\":";
            melm::json_array(node, tensor->ne);
            node << ",\"nb\":";
            melm::json_array(node, tensor->nb);
            node << ",\"ggml_type\":" << int(tensor->type) << ",\"transfer_deadline\":null}";
            state.out.line(node.str());
            if (const auto layer = layer_from(name, "ffn_moe_topk-")) {
                state.routes(tensor, *layer, true, completed);
            } else if (const auto layer = layer_from(name, state.shape.weights)) {
                state.routes(tensor, *layer, false, completed);
            } else if (!name.starts_with("ffn_moe_out-")) {
                state.feature_values(tensor, name, completed);
            }
            return true;
        } catch (const std::exception & error) {
            state.problem = std::string(ggml_get_name(tensor)) + ": " + error.what();
            return false;
        }
    }

    void check_call() const {
        require(problem.empty(), problem);
        for (const int layer : shape.routed) {
            const auto count = melm::executed_indices(*call, layer == shape.layers - 1).size();
            const auto found = routed.find(layer);
            require(found != routed.end() && found->second.ids.size() == count &&
                        found->second.weights.size() == count,
                    "missing or incomplete native observations at layer " + std::to_string(layer));
        }
    }
};

struct CaseResult {
    std::vector<std::vector<float>> logits;
    std::vector<std::map<int, RouteLayer>> routes;
};

enum class Mode { reference, repeat, routes, features };

const char * mode_name(Mode mode) {
    switch (mode) {
        case Mode::reference: return "reference";
        case Mode::repeat: return "repeat";
        case Mode::routes: return "routes";
        case Mode::features: return "features";
    }
    throw std::runtime_error("unknown observation mode");
}

CaseResult run_case(llama_model * model, const ModelShape & shape, const std::vector<int> & prompt,
                    const std::vector<int> & continuation, Mode mode, melm::Writer & out) {
    auto input = prompt;
    input.insert(input.end(), continuation.begin(), continuation.end());
    const auto calls = melm::make_calls(prompt, continuation);
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    require(vocab > 0 && vocab <= 250000, "unsupported vocabulary size");
    for (int token : input) {
        require(token < vocab, "token exceeds checkpoint vocabulary");
    }
    const bool captured = mode == Mode::routes || mode == Mode::features;
    const auto request = std::string(mode_name(mode)) + "-" + std::to_string(prompt.size());
    Capture capture{shape, input, prompt.size(), out, mode == Mode::features, request,
                    nullptr, 0, {}, {}, {}, {}};

    auto params = llama_context_default_params();
    params.n_ctx = 2048;
    params.n_batch = 128;
    params.n_ubatch = 64;
    params.n_seq_max = 1;
    params.n_outputs_max = 1;
    params.n_outputs_max_per_seq = 1;
    params.n_threads = 8;
    params.n_threads_batch = 8;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.type_k = GGML_TYPE_Q8_0;
    params.type_v = GGML_TYPE_Q8_0;
    params.embeddings = false;
    params.no_perf = true;
    params.moe_cache_size = 0;
    params.moe_cache_cpu_share = 0;
    if (captured) {
        params.cb_eval = Capture::callback;
        params.cb_eval_user_data = &capture;
    }
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model, params), llama_free);
    require(bool(context), request + ": cannot create context");

    struct Batch {
        llama_batch value = llama_batch_init(64, 0, 1);
        ~Batch() { llama_batch_free(value); }
    } batch;
    require(batch.value.token && batch.value.pos && batch.value.n_seq_id &&
                batch.value.seq_id && batch.value.logits, "batch allocation failed");

    CaseResult result;
    for (const auto & call : calls) {
        capture.call = &call;
        capture.asks.clear();
        capture.routed.clear();
        auto row = capture.event("batch");
        row << ",\"sequence\":0,\"observed_input_ns\":" << clock_ns() << ",\"rows\":[";
        batch.value.n_tokens = int32_t(call.rows.size());
        for (std::size_t i = 0; i < call.rows.size(); ++i) {
            const auto & input_row = call.rows[i];
            batch.value.token[i] = input_row.token;
            batch.value.pos[i] = llama_pos(input_row.position);
            batch.value.n_seq_id[i] = 1;
            batch.value.seq_id[i][0] = 0;
            batch.value.logits[i] = input_row.output;
            if (i) {
                row << ',';
            }
            row << "{\"position\":" << input_row.position << ",\"token\":" << input_row.token
                << ",\"output\":" << (input_row.output ? "true" : "false") << '}';
        }
        row << "],\"last_layer_rows\":";
        melm::json_array(row, melm::executed_indices(call, true));
        row << '}';
        out.line(row.str());

        const int code = llama_decode(context.get(), batch.value);
        llama_synchronize(context.get());
        try {
            require(capture.problem.empty(), capture.problem);
            require(code == 0, "llama_decode returned " + std::to_string(code));
            if (captured) {
                capture.check_call();
                result.routes.push_back(std::move(capture.routed));
            }
            const auto * logits = llama_get_logits_ith(context.get(), batch.value.n_tokens - 1);
            require(logits != nullptr, "requested output row did not produce logits");
            result.logits.emplace_back(logits, logits + vocab);
        } catch (const std::exception & error) {
            throw std::runtime_error(request + ", call " + std::to_string(capture.call_id) + ": " + error.what());
        }
        capture.call = nullptr;
        ++capture.call_id;
    }
    if (mode == Mode::features) {
        for (const char * name : {"ple_embd", "ple_gated_value-1", "l_last-0"}) {
            require(capture.sampled[name].size() == melm::dense_positions_per_case,
                    request + ": missing sparse feature rows for " + name);
        }
    }
    out.line("{\"kind\":\"case_complete\",\"request\":\"" + request + "\"}");
    return result;
}

double parity(const CaseResult & reference, const CaseResult & target, double tolerance,
              const std::string & case_name) {
    require(reference.logits.size() == target.logits.size(), "parity output count mismatch");
    double maximum = 0;
    for (std::size_t i = 0; i < reference.logits.size(); ++i) {
        try {
            const auto diff = melm::compare(reference.logits[i], target.logits[i]);
            melm::check_parity(diff, tolerance, true);
            maximum = std::max(maximum, diff.abs_max);
        } catch (const std::exception & error) {
            throw std::runtime_error(case_name + ", output call " + std::to_string(i) + ": " + error.what());
        }
    }
    return maximum;
}

void route_parity(const CaseResult & routes, const CaseResult & features) {
    require(routes.routes.size() == features.routes.size(), "route parity call count differs");
    for (std::size_t i = 0; i < routes.routes.size(); ++i) {
        for (const auto & [layer, baseline] : routes.routes[i]) {
            const auto & candidate = features.routes[i].at(layer);
            for (std::size_t row = 0; row < baseline.ids.size(); ++row) {
                const auto location = " at call " + std::to_string(i) + ", layer " +
                    std::to_string(layer) + ", executed row " + std::to_string(row);
                require(baseline.ids[row] == candidate.ids[row], "native route divergence" + location);
                require(baseline.weights[row] == candidate.weights[row], "mixture weight divergence" + location);
            }
        }
    }
}

void observe(llama_model * model, const ModelShape & shape, const std::vector<int> & prompt,
             const std::vector<int> & decode, melm::Writer & out) {
    const auto base = run_case(model, shape, prompt, decode, Mode::reference, out);
    const auto tolerance = parity(base,
        run_case(model, shape, prompt, decode, Mode::repeat, out),
        std::numeric_limits<double>::infinity(), "reference repeat");
    const auto routes = run_case(model, shape, prompt, decode, Mode::routes, out);
    const auto features = run_case(model, shape, prompt, decode, Mode::features, out);
    const auto routes_delta = parity(base, routes, tolerance, "routes vs reference");
    const auto features_delta = parity(base, features, tolerance, "features vs reference");
    route_parity(routes, features);
    std::ostringstream row;
    row << std::setprecision(9) << "{\"kind\":\"parity\",\"prompt_tokens\":" << prompt.size()
        << ",\"reference_max_abs\":" << tolerance << ",\"routes_max_abs\":" << routes_delta
        << ",\"features_max_abs\":" << features_delta << ",\"routes_and_weights_equal\":true}";
    out.line(row.str());
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--inspect-shards") {
            const auto shape = inventory(argv[2]);
            std::cout << "{\"scope\":\"gguf_headers_only\",\"trunk_layers\":" << shape.layers
                      << ",\"expert_count\":" << shape.experts << ",\"top_k\":" << shape.top_k
                      << ",\"mixture_node_prefix\":\"" << shape.weights << "\",\"routed_layers\":";
            melm::json_array(std::cout, shape.routed);
            std::cout << "}\n";
            return 0;
        }
        require(argc == 9,
                "usage: melm-observer SHARD1 host29|host33 ROCm0 TRACE SHORT_PROMPT SHORT_DECODE LONG_PROMPT LONG_DECODE");
        const std::string profile = argv[2];
        require(profile == "host29" || profile == "host33", "unsupported placement profile");
        require(std::string_view(argv[3]) == "ROCm0", "expected a single isolated ROCm0 device");
        for (const char * env : {"LLAMA_MOE_RANDOM_ROUTING", "LLAMA_MOE_CACHE_TRACE",
                                "GGML_CUDA_DISABLE_FUSION", "LLAMA_GRAPH_REUSE_DISABLE"}) {
            require(std::getenv(env) == nullptr, std::string("unexpected runtime override: ") + env);
        }
        const auto prompt_short = melm::tokens(argv[5], 17);
        const auto decode_short = melm::tokens(argv[6], 16);
        const auto prompt_long = melm::tokens(argv[7], 129);
        const auto decode_long = melm::tokens(argv[8], 16);
        const auto shape = inventory(argv[1]);

        melm::Writer out(argv[4]);
        std::ostringstream manifest;
        manifest << "{\"kind\":\"header\",\"schema\":\"melm-cache.observer.v1\",\"profile\":\"" << profile
                 << "\",\"clock\":\"monotonic_host\",\"deadline_class\":\"unverified_transfer_deadline\""
                 << ",\"top_k\":" << shape.top_k << ",\"expert_count\":" << shape.experts
                 << ",\"trunk_layers\":" << shape.layers << ",\"routed_layers\":";
        melm::json_array(manifest, shape.routed);
        manifest << '}';
        out.line(manifest.str());

        llama_backend_init();
        struct Backend { ~Backend() { llama_backend_free(); } } backend;
        const auto device = ggml_backend_dev_by_name(argv[3]);
        require(device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                    std::string_view(ggml_backend_dev_description(device)).find("9070 XT") != std::string_view::npos,
                "expected qualified RX 9070 XT ROCm device");
        ggml_backend_dev_t devices[] = {device, nullptr};
        const char * placement = profile == "host29" ?
            "blk\\.(29|3[0-9]|40)\\.ffn_.*_exps\\.weight" :
            "blk\\.(3[3-9]|40)\\.ffn_.*_exps\\.weight";
        const llama_model_tensor_buft_override overrides[] = {
            {placement, ggml_backend_cpu_buffer_type()},
            {"^per_layer_token_embd\\.weight$", ggml_backend_cpu_buffer_type()},
            {nullptr, nullptr},
        };
        auto params = llama_model_default_params();
        params.devices = devices;
        params.n_gpu_layers = -1;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.lazy_mode = LLAMA_LAZY_MODE_OFF;
        params.tensor_buft_overrides = overrides;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        require(bool(model), "model load failed");
        require(llama_model_n_layer(model.get()) == shape.layers &&
                    llama_model_n_layer_nextn(model.get()) == 1,
                "loaded model does not match the verified trunk inventory");
        observe(model.get(), shape, prompt_short, decode_short, out);
        observe(model.get(), shape, prompt_long, decode_long, out);
        out.line("{\"kind\":\"complete\",\"scope\":\"behavioral_observation_only\"}");
    } catch (const std::exception & error) {
        std::cerr << "observer stopped: " << error.what() << '\n';
        return 1;
    }
}
