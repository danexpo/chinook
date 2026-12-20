// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Chris / KD0CQ - TheMadCatter
// NemoChonk-Volta engine for Mistral 5 Nano; contributed under the repo-root MIT LICENSE.
// OpenAI-compatible HTTP server for Nemochonk-Volta (Mistral 5 Nano on TP=2 Tesla V100s).
// Links directly to fn::nemochonk::NemochonkEngine, llama vocab, cpp-httplib, and nlohmann/json.

#include "fn/fnfl.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <cpp-httplib/httplib.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using json = nlohmann::json;

static std::string json_str(const json & obj, const char * key, const std::string & def = "") {
    if (obj.is_object() && obj.contains(key) && obj[key].is_string()) {
        return obj[key].get<std::string>();
    }
    return def;
}

static bool json_bool(const json & obj, const char * key, bool def = false) {
    if (obj.is_object() && obj.contains(key) && obj[key].is_boolean()) {
        return obj[key].get<bool>();
    }
    return def;
}

// Tekken-num3 special token IDs for Mistral 5 Nano (verified from tekken.json & GGUF)
static constexpr int32_t TOK_BOS         = 1;  // <s>
static constexpr int32_t TOK_EOS         = 2;  // </s>
static constexpr int32_t TOK_TOOL_CALLS  = 9;  // [TOOL_CALLS]
static constexpr int32_t TOK_ARGS        = 32; // [ARGS]
static constexpr int32_t TOK_CALL_ID     = 33; // [CALL_ID]
static constexpr int32_t TOK_THINK_OPEN  = 34; // [THINK]
static constexpr int32_t TOK_THINK_CLOSE = 35; // [/THINK]

static httplib::Server * g_svr = nullptr;
static std::atomic<bool> g_stop_requested{false};

static void handle_signal(int sig) {
    (void) sig;
    g_stop_requested.store(true);
    if (g_svr) g_svr->stop();
}

// Python/Jinja-compatible JSON serializer (uses ": " and ", " separators, matching tokenizer.chat_template | tojson).
static std::string tojson_py(const json & j) {
    if (j.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += json(it.key()).dump();
            out += ": ";
            out += tojson_py(it.value());
        }
        out += "}";
        return out;
    }
    if (j.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < j.size(); ++i) {
            if (i > 0) out += ", ";
            out += tojson_py(j[i]);
        }
        out += "]";
        return out;
    }
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

static std::string gen_id(const std::string & prefix, size_t n = 16) {
    static const char alphabet[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    static std::mutex rng_mtx;
    static std::mt19937_64 rng(std::random_device{}());
    std::lock_guard<std::mutex> lk(rng_mtx);
    std::string out = prefix;
    out.reserve(prefix.size() + n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(alphabet[rng() % (sizeof(alphabet) - 1)]);
    }
    return out;
}

static int64_t unix_now() {
    return (int64_t) std::time(nullptr);
}

// Extract complete UTF-8 prefix from pending buffer, leaving any incomplete trailing multi-byte sequence in pending.
static std::string pop_valid_utf8(std::string & pending, bool flush_all = false) {
    if (pending.empty()) return {};
    size_t n = pending.size();
    size_t good_end = n;
    if (!flush_all) {
        size_t start = (n >= 4) ? (n - 3) : 0;
        for (size_t i = n; i > start; --i) {
            unsigned char c = (unsigned char) pending[i - 1];
            if ((c & 0x80) == 0) {
                break;
            }
            if ((c & 0xC0) == 0xC0) {
                size_t expected = 1;
                if ((c & 0xE0) == 0xC0) expected = 2;
                else if ((c & 0xF0) == 0xE0) expected = 3;
                else if ((c & 0xF8) == 0xF0) expected = 4;
                size_t have = n - (i - 1);
                if (have < expected) {
                    good_end = i - 1;
                }
                break;
            }
        }
    }
    std::string out = pending.substr(0, good_end);
    pending.erase(0, good_end);
    return out;
}

// Sanitize UTF-8 so nlohmann::json::dump() never throws on malformed bytes.
static std::string sanitize_utf8(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char) s[i];
        if (c < 0x80) {
            out.push_back((char) c);
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < n && ((unsigned char) s[i + 1] & 0xC0) == 0x80) {
            out.append(s, i, 2);
            i += 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < n &&
                   ((unsigned char) s[i + 1] & 0xC0) == 0x80 &&
                   ((unsigned char) s[i + 2] & 0xC0) == 0x80) {
            out.append(s, i, 3);
            i += 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < n &&
                   ((unsigned char) s[i + 1] & 0xC0) == 0x80 &&
                   ((unsigned char) s[i + 2] & 0xC0) == 0x80 &&
                   ((unsigned char) s[i + 3] & 0xC0) == 0x80) {
            out.append(s, i, 4);
            i += 4;
        } else {
            out += "\xEF\xBF\xBD";
            i += 1;
        }
    }
    return out;
}

// Render message content matching the official Mistral 5 Nano GGUF chat_template.jinja.
static bool render_message_content(const json & message, const std::string & role, bool & state_text,
                                   std::string & out, std::string & err) {
    std::string sep = state_text ? "\n\n" : "";
    if (!message.contains("content") || message["content"].is_null()) {
        return true;
    }
    const auto & c = message["content"];
    if (c.is_string()) {
        const std::string s = c.get<std::string>();
        if (!s.empty()) {
            out += sep;
            out += s;
            state_text = true;
        }
        return true;
    }
    if (c.is_array()) {
        for (const auto & part : c) {
            if (!part.is_object()) continue;
            std::string ptype = json_str(part, "type");
            if (ptype == "text") {
                std::string txt = json_str(part, "text");
                if (!txt.empty()) {
                    out += sep;
                    out += txt;
                    sep.clear();
                    state_text = true;
                }
            } else if ((ptype == "image" || ptype == "image_url") && (role == "user" || role == "tool")) {
                out += "[IMG]";
                sep.clear();
                state_text = false;
            } else if (ptype == "thinking" && role == "assistant") {
                out += "[THINK]";
                out += json_str(part, "thinking");
                sep.clear();
                state_text = false;
                bool closed = json_bool(part, "closed", true);
                if (closed) out += "[/THINK]";
            } else {
                err = "Unsupported content part type '" + ptype + "' for role '" + role + "'";
                return false;
            }
        }
        return true;
    }
    err = "Unsupported content type for role '" + role + "'";
    return false;
}

// Render OpenAI chat messages + tools + reasoning_effort into the exact Mistral/Tekken prompt string
// (without leading <s>, since llama_tokenize(..., add_special=true, parse_special=true) prepends BOS token 1).
static bool render_mistral_chat_template(const json & req, std::string & prompt_out, std::string & err) {
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty()) {
        err = "'messages' must be a non-empty array";
        return false;
    }

    // Normalize roles ("developer" -> "system")
    std::vector<json> messages;
    messages.reserve(req["messages"].size());
    for (const auto & m : req["messages"]) {
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) {
            err = "Each message must be an object with a string 'role'";
            return false;
        }
        json mc = m;
        if (mc["role"].get<std::string>() == "developer") {
            mc["role"] = "system";
        }
        messages.push_back(std::move(mc));
    }

    // Filter tools according to tool_choice
    json effective_tools = json::array();
    bool include_tools = true;
    std::string forced_fn_name;
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const auto & tc = req["tool_choice"];
        if (tc.is_string()) {
            std::string s = tc.get<std::string>();
            if (s == "none") include_tools = false;
        } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object()) {
            forced_fn_name = json_str(tc["function"], "name");
        }
    }
    if (include_tools && req.contains("tools") && req["tools"].is_array()) {
        for (const auto & t : req["tools"]) {
            if (!t.is_object() || !t.contains("function") || !t["function"].is_object()) continue;
            if (!forced_fn_name.empty() && json_str(t["function"], "name") != forced_fn_name) continue;
            effective_tools.push_back(t);
        }
        if (effective_tools.empty() && !forced_fn_name.empty()) {
            effective_tools = req["tools"];
        }
    }

    // reasoning_effort (default "high"; Mistral template allows "low", "high", "max")
    std::string effort = "high";
    if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
        effort = req["reasoning_effort"].get<std::string>();
        if (effort == "xhigh") effort = "max";
        else if (effort == "medium") effort = "high";
        if (effort != "low" && effort != "high" && effort != "max") {
            err = "reasoning_effort must be one of: low, high, max";
            return false;
        }
    }

    // Optional response_format json_schema
    json schema_val = nullptr;
    if (req.contains("response_format") && req["response_format"].is_object()) {
        const auto & rf = req["response_format"];
        if (json_str(rf, "type") == "json_schema" && rf.contains("json_schema") && rf["json_schema"].is_object()) {
            if (rf["json_schema"].contains("schema")) {
                schema_val = rf["json_schema"]["schema"];
            }
        }
    }

    std::string out;
    bool first_user = true;
    bool ns_text = false;
    std::vector<json> ns_calls;
    std::vector<json> ns_results;

    const size_t n_msg = messages.size();
    for (size_t i = 0; i < n_msg; ++i) {
        const auto & msg = messages[i];
        const std::string role = msg["role"].get<std::string>();
        const bool first = (i == 0) || (messages[i - 1]["role"].get<std::string>() != role);
        const bool last  = (i + 1 == n_msg) || (messages[i + 1]["role"].get<std::string>() != role);

        if (first || role == "system") {
            ns_text = false;
        }

        if (role == "system") {
            out += "[SYSTEM_PROMPT]";
            if (!render_message_content(msg, role, ns_text, out, err)) return false;
            out += "[/SYSTEM_PROMPT]";
        } else if (role == "user") {
            if (first_user) {
                first_user = false;
                if (!effective_tools.empty()) {
                    out += "[AVAILABLE_TOOLS][";
                    for (size_t ti = 0; ti < effective_tools.size(); ++ti) {
                        const auto & fn = effective_tools[ti]["function"];
                        json spec = {
                            {"name",        json_str(fn, "name")},
                            {"description", fn.contains("description") && fn["description"].is_string() ? fn["description"].get<std::string>() : ""},
                            {"parameters",  fn.contains("parameters") && !fn["parameters"].is_null() ? fn["parameters"] : json::object()}
                        };
                        json wrapper = {{"type", "function"}, {"function", spec}};
                        out += tojson_py(wrapper);
                        if (ti + 1 < effective_tools.size()) out += ", ";
                    }
                    out += "][/AVAILABLE_TOOLS]";
                }
                json settings = {{"reasoning_effort", effort}};
                if (!schema_val.is_null()) {
                    settings["json_schema"] = schema_val;
                }
                out += "[MODEL_SETTINGS]";
                out += tojson_py(settings);
                out += "[/MODEL_SETTINGS]";
            }
            if (first) out += "[INST]";
            if (!render_message_content(msg, role, ns_text, out, err)) return false;
            if (last) out += "[/INST]";
        } else if (role == "assistant") {
            if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
                std::string rc = msg["reasoning_content"].get<std::string>();
                if (!rc.empty()) {
                    out += "[THINK]";
                    out += rc;
                    out += "[/THINK]";
                    ns_text = false;
                }
            }
            if (!render_message_content(msg, role, ns_text, out, err)) return false;
            if (first) ns_calls.clear();
            if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
                for (const auto & tc : msg["tool_calls"]) {
                    ns_calls.push_back(tc);
                }
            }
            if (last) {
                for (const auto & call : ns_calls) {
                    if (!call.is_object() || !call.contains("function") || !call["function"].is_object()) continue;
                    const auto & fn = call["function"];
                    std::string fname = json_str(fn, "name");
                    std::string args_str = "{}";
                    if (fn.contains("arguments") && !fn["arguments"].is_null()) {
                        if (fn["arguments"].is_string()) {
                            args_str = fn["arguments"].get<std::string>();
                        } else {
                            args_str = tojson_py(fn["arguments"]);
                        }
                    }
                    out += "[TOOL_CALLS]";
                    out += fname;
                    out += "[ARGS]";
                    out += args_str;
                }
                bool is_prefix = msg.contains("prefix") && msg["prefix"].is_boolean() && msg["prefix"].get<bool>();
                if (!is_prefix) {
                    out += "</s>";
                }
            }
        } else if (role == "tool") {
            ns_results.push_back(msg);
            if (last) {
                std::vector<std::string> ids;
                for (const auto & c : ns_calls) {
                    if (c.is_object() && c.contains("id") && c["id"].is_string()) {
                        std::string id = c["id"].get<std::string>();
                        if (!id.empty()) ids.push_back(id);
                    }
                }
                for (const auto & id : ids) {
                    for (const auto & r : ns_results) {
                        if (r.contains("tool_call_id") && r["tool_call_id"].is_string() &&
                            r["tool_call_id"].get<std::string>() == id) {
                            bool tmp = false;
                            out += "[TOOL_RESULTS]";
                            if (!render_message_content(r, "tool", tmp, out, err)) return false;
                            out += "[/TOOL_RESULTS]";
                        }
                    }
                }
                for (const auto & r : ns_results) {
                    std::string tid = (r.contains("tool_call_id") && r["tool_call_id"].is_string())
                                      ? r["tool_call_id"].get<std::string>() : "";
                    bool in_ids = !tid.empty() && (std::find(ids.begin(), ids.end(), tid) != ids.end());
                    if (!in_ids) {
                        bool tmp = false;
                        out += "[TOOL_RESULTS]";
                        if (!render_message_content(r, "tool", tmp, out, err)) return false;
                        out += "[/TOOL_RESULTS]";
                    }
                }
                ns_results.clear();
                ns_calls.clear();
            }
        } else {
            err = "Unsupported role: " + role;
            return false;
        }
    }

    prompt_out = std::move(out);
    return true;
}

// Exact stochastic sampler from full logits vector (temperature > 0, top_k, top_p, seeded mt19937_64).
static int32_t sample_from_logits(const std::vector<float> & logits, float temperature,
                                  float top_p, int top_k, std::mt19937_64 & rng) {
    const int V = (int) logits.size();
    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    struct Cand { int32_t id; float val; };
    std::vector<Cand> cands;
    if (top_k > 0 && top_k < V) {
        cands.resize((size_t) V);
        for (int i = 0; i < V; ++i) cands[(size_t) i] = {i, logits[(size_t) i]};
        std::nth_element(cands.begin(), cands.begin() + top_k, cands.end(),
                         [](const Cand & a, const Cand & b) { return a.val > b.val; });
        cands.resize((size_t) top_k);
    } else {
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t) i] > max_l) max_l = logits[(size_t) i];
        const float thresh = max_l - 25.0f * temperature;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t) i] >= thresh) cands.push_back({i, logits[(size_t) i]});
        }
    }

    if (cands.empty()) return 0;
    float max_l = cands[0].val;
    for (const auto & c : cands) if (c.val > max_l) max_l = c.val;
    if (!std::isfinite(max_l)) return cands[0].id;

    const float inv_t = 1.0f / temperature;
    double sum = 0.0;
    for (auto & c : cands) {
        c.val = std::exp((c.val - max_l) * inv_t);
        sum += c.val;
    }
    if (sum <= 0.0) return cands[0].id;
    const float inv_sum = (float)(1.0 / sum);
    for (auto & c : cands) c.val *= inv_sum;

    if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1) {
        std::sort(cands.begin(), cands.end(), [](const Cand & a, const Cand & b) { return a.val > b.val; });
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < cands.size(); ++i) {
            cum += cands[i].val;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        cands.resize(keep);
        double new_sum = 0.0;
        for (const auto & c : cands) new_sum += c.val;
        double u = std::uniform_real_distribution<double>(0.0, new_sum)(rng);
        double acc = 0.0;
        for (const auto & c : cands) {
            acc += c.val;
            if (u <= acc) return c.id;
        }
        return cands.back().id;
    }

    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    double acc = 0.0;
    for (const auto & c : cands) {
        acc += c.val;
        if (u <= acc) return c.id;
    }
    return cands.back().id;
}

struct SamplingParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int max_tokens = 4096;
    bool has_seed = false;
    uint64_t seed = 0;
    std::vector<std::string> stop;
};

static bool parse_sampling_params(const json & req, int max_ctx, int prompt_tokens,
                                  SamplingParams & out, std::string & err) {
    if (req.contains("temperature") && !req["temperature"].is_null()) {
        if (!req["temperature"].is_number()) { err = "temperature must be a number"; return false; }
        out.temperature = req["temperature"].get<float>();
        if (out.temperature < 0.0f) { err = "temperature must be >= 0"; return false; }
    }
    if (req.contains("top_p") && !req["top_p"].is_null()) {
        if (!req["top_p"].is_number()) { err = "top_p must be a number"; return false; }
        out.top_p = req["top_p"].get<float>();
    }
    if (req.contains("top_k") && !req["top_k"].is_null()) {
        if (!req["top_k"].is_number_integer()) { err = "top_k must be an integer"; return false; }
        out.top_k = req["top_k"].get<int>();
    }
    int avail = std::max(1, max_ctx - prompt_tokens);
    out.max_tokens = avail;
    if (req.contains("max_completion_tokens") && !req["max_completion_tokens"].is_null()) {
        if (!req["max_completion_tokens"].is_number_integer()) { err = "max_completion_tokens must be an integer"; return false; }
        int64_t req_mt = req["max_completion_tokens"].get<int64_t>();
        out.max_tokens = (int) std::min<int64_t>(avail, std::max<int64_t>(1, req_mt));
    } else if (req.contains("max_tokens") && !req["max_tokens"].is_null()) {
        if (!req["max_tokens"].is_number_integer()) { err = "max_tokens must be an integer"; return false; }
        int64_t req_mt = req["max_tokens"].get<int64_t>();
        out.max_tokens = (int) std::min<int64_t>(avail, std::max<int64_t>(1, req_mt));
    }
    if (req.contains("seed") && !req["seed"].is_null()) {
        if (!req["seed"].is_number_integer()) { err = "seed must be an integer"; return false; }
        out.has_seed = true;
        out.seed = (uint64_t) req["seed"].get<int64_t>();
    }
    if (req.contains("stop") && !req["stop"].is_null()) {
        if (req["stop"].is_string()) {
            std::string s = req["stop"].get<std::string>();
            if (!s.empty()) out.stop.push_back(s);
        } else if (req["stop"].is_array()) {
            for (const auto & item : req["stop"]) {
                if (item.is_string()) {
                    std::string s = item.get<std::string>();
                    if (!s.empty()) out.stop.push_back(s);
                }
            }
        }
    }
    return true;
}

static json make_openai_error(const std::string & message, const std::string & type = "invalid_request_error",
                              const std::string & param = "", const std::string & code = "") {
    json e = {
        {"message", message},
        {"type", type},
        {"param", param.empty() ? json(nullptr) : json(param)},
        {"code", code.empty() ? json(nullptr) : json(code)}
    };
    return json{{"error", e}};
}

struct ParsedToolCall {
    int index = 0;
    std::string id;
    std::string name;
    std::string arguments;
};

struct ServerContext {
    fn::nemochonk::NemochonkEngine engine;
    llama_vocab * vocab = nullptr;
    std::mutex engine_mtx;
    std::string alias = "mistral-5-nano-preview";
    int max_ctx = 65536;
    int draft_k = 3;
    bool use_mtp = true;
    bool use_prefix_cache = true;
    int  prefix_cache_stride = 4096;
    int64_t created_ts = 0;

    std::vector<int32_t> tokenize(const std::string & text, bool add_special, bool parse_special) const {
        std::vector<llama_token> toks(text.size() + 32);
        int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), add_special, parse_special);
        if (n < 0) {
            toks.resize((size_t)(-n));
            n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), add_special, parse_special);
        }
        if (n < 0) n = 0;
        toks.resize((size_t) n);
        return toks;
    }

    std::string token_to_piece(int32_t tok, bool special = false) const {
        char buf[512];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, special);
        if (n < 0) {
            std::string big((size_t)(-n), '\0');
            n = llama_token_to_piece(vocab, tok, big.data(), (int) big.size(), 0, special);
            if (n > 0) big.resize((size_t) n);
            else big.clear();
            return big;
        }
        return std::string(buf, (size_t) n);
    }
};

// Check if text contains any stop sequence; if so, return earliest match position.
static size_t find_stop_seq(const std::string & text, const std::vector<std::string> & stops) {
    size_t best = std::string::npos;
    for (const auto & st : stops) {
        if (st.empty()) continue;
        size_t pos = text.find(st);
        if (pos != std::string::npos && pos < best) best = pos;
    }
    return best;
}

static size_t max_stop_len(const std::vector<std::string> & stops) {
    size_t m = 0;
    for (const auto & s : stops) m = std::max(m, s.size());
    return m;
}

// Run generation (prefill + decode) invoking on_token(int32_t tok) -> bool (return false to stop early).
// Caller MUST hold ctx.engine_mtx.
struct GenMetrics {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    bool hit_eos = false;
    bool hit_length = false;
};

template <typename Fn>
static GenMetrics run_generation(ServerContext & ctx, const std::vector<int32_t> & prompt_toks,
                                 const SamplingParams & sp, Fn && on_token) {
    GenMetrics gm;
    gm.prompt_tokens = (int) prompt_toks.size();
    const bool greedy = (sp.temperature <= 0.0f);
    const bool use_mtp = ctx.use_mtp && ctx.engine.mtp_loaded();

    std::mt19937_64 rng(sp.has_seed ? sp.seed : std::random_device{}());
    std::vector<float> logits;

    auto t0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (ctx.use_prefix_cache) {
        next_tok = ctx.engine.prefill_cached(prompt_toks.data(), (int) prompt_toks.size(), &gm.cached_tokens);
    } else {
        ctx.engine.reset();
        next_tok = ctx.engine.prefill_batch(prompt_toks.data(), (int) prompt_toks.size(), 0);
    }
    if (!greedy) {
        ctx.engine.compute_last_logits(logits);
        next_tok = sample_from_logits(logits, sp.temperature, sp.top_p, sp.top_k, rng);
    }
    auto t1 = std::chrono::steady_clock::now();
    gm.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    int pos = (int) prompt_toks.size();
    auto emit = [&](int32_t tok) -> bool {
        gm.completion_tokens++;
        if (tok == TOK_EOS) {
            gm.hit_eos = true;
            return false;
        }
        return on_token(tok);
    };

    bool keep_going = emit(next_tok);
    if (keep_going && gm.completion_tokens >= sp.max_tokens) {
        gm.hit_length = true;
        keep_going = false;
    }

    auto td0 = std::chrono::steady_clock::now();
    std::vector<int32_t> mtp_out;
    while (keep_going && pos < ctx.max_ctx - 1) {
        if (use_mtp && (ctx.max_ctx - 1 - pos) >= ctx.draft_k + 1) {
            mtp_out.clear();
            int em = 0;
            if (greedy) {
                em = ctx.engine.step_greedy_mtp(next_tok, pos, ctx.draft_k, mtp_out);
            } else {
                uint64_t rng_st = rng();
                em = ctx.engine.step_sampled_mtp(next_tok, pos, ctx.draft_k,
                                                 sp.temperature, sp.top_p, sp.top_k, rng_st, mtp_out);
            }
            for (int i = 0; i < em && keep_going; ++i) {
                next_tok = mtp_out[(size_t) i];
                pos++;
                keep_going = emit(next_tok);
                if (keep_going && gm.completion_tokens >= sp.max_tokens) {
                    gm.hit_length = true;
                    keep_going = false;
                }
            }
        } else {
            next_tok = ctx.engine.step_greedy(next_tok, pos++);
            if (!greedy) {
                ctx.engine.compute_last_logits(logits);
                next_tok = sample_from_logits(logits, sp.temperature, sp.top_p, sp.top_k, rng);
            }
            keep_going = emit(next_tok);
            if (keep_going && gm.completion_tokens >= sp.max_tokens) {
                gm.hit_length = true;
                keep_going = false;
            }
        }
    }
    if (keep_going && pos >= ctx.max_ctx - 1) {
        gm.hit_length = true;
    }
    auto td1 = std::chrono::steady_clock::now();
    gm.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    return gm;
}

static void add_cors_headers(httplib::Response & res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
}

static void print_usage() {
    std::fprintf(stderr,
        "Usage: fnfl-nemochonk-server [options]\n"
        "  --model <gguf>       Main trunk GGUF path\n"
        "  --mtp-path <gguf>    MTP block 40 GGUF path\n"
        "  --no-mtp             Disable MTP speculative decoding\n"
        "  --no-prefix-cache    Disable recurrent-checkpoint prefix caching\n"
        "  --gpus <g0,g1>       CUDA device indices (default: 0,1)\n"
        "  --max-ctx <N>        Maximum context length (default: 65536)\n"
        "  --draft-k <K>        MTP draft depth 1..3 (default: 3)\n"
        "  --host <addr>        Bind host (default: 127.0.0.1)\n"
        "  --port <port>        Bind port (default: 8099)\n"
        "  --alias <name>       Served model name (default: mistral-5-nano-preview)\n"
        "  --no-graph           Disable CUDA Graphs\n");
}

int main(int argc, char ** argv) {
    // Defaults can be overridden with --model / --mtp-path, or with NEMOCHONK_MODEL_DIR.
    const char * env_dir = std::getenv("NEMOCHONK_MODEL_DIR");
    const std::string model_dir = env_dir ? env_dir : "/models/NemoChonk-Nano-95B-A7B-Preview-GGUF";
    std::string model_path = model_dir + "/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf";
    std::string mtp_path   = model_dir + "/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf";
    std::string host = "127.0.0.1";
    int port = 8099;
    int gpu0 = 0, gpu1 = 1;
    bool use_graph = true;

    ServerContext ctx;
    ctx.created_ts = unix_now();

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "--mtp-path") == 0 && i + 1 < argc) { mtp_path = argv[++i]; ctx.use_mtp = true; }
        else if (std::strcmp(argv[i], "--no-mtp") == 0) ctx.use_mtp = false;
        else if (std::strcmp(argv[i], "--no-prefix-cache") == 0) ctx.use_prefix_cache = false;
        else if (std::strcmp(argv[i], "--gpus") == 0 && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d,%d", &gpu0, &gpu1) != 2) { print_usage(); return 1; }
        }
        else if (std::strcmp(argv[i], "--max-ctx") == 0 && i + 1 < argc) ctx.max_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--draft-k") == 0 && i + 1 < argc) ctx.draft_k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) host = argv[++i];
        else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) port = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--alias") == 0 && i + 1 < argc) ctx.alias = argv[++i];
        else if (std::strcmp(argv[i], "--no-graph") == 0) use_graph = false;
        else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) { print_usage(); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", argv[i]); print_usage(); return 1; }
    }

    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::setvbuf(stderr, nullptr, _IOLBF, 0);

    std::printf("[nemochonk-server] Loading vocab from %s...\n", model_path.c_str());
    ctx.vocab = llama_vocab_load_from_file(model_path.c_str());
    if (!ctx.vocab) {
        std::fprintf(stderr, "[nemochonk-server] Failed to load vocab from %s\n", model_path.c_str());
        return 1;
    }

    std::string err;
    std::printf("[nemochonk-server] Loading trunk model onto GPUs (%d, %d), max_ctx=%d...\n", gpu0, gpu1, ctx.max_ctx);
    auto t_load0 = std::chrono::steady_clock::now();
    if (!ctx.engine.load(model_path, gpu0, gpu1, ctx.max_ctx, err)) {
        std::fprintf(stderr, "[nemochonk-server] Engine load failed: %s\n", err.c_str());
        llama_vocab_free(ctx.vocab);
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    ctx.engine.enable_cuda_graph(use_graph);
    std::printf("[nemochonk-server] Trunk loaded in %.2f s (P2P=%s, CUDAGraph=%s)\n",
                load_s, ctx.engine.p2p_enabled() ? "ON" : "HOST-FALLBACK", use_graph ? "ON" : "OFF");

    ctx.engine.enable_prefix_cache(ctx.use_prefix_cache, ctx.prefix_cache_stride);
    if (ctx.use_mtp) {
        auto tm0 = std::chrono::steady_clock::now();
        if (!ctx.engine.load_mtp(mtp_path, err)) {
            std::fprintf(stderr, "[nemochonk-server] MTP load failed: %s\n", err.c_str());
            llama_vocab_free(ctx.vocab);
            return 1;
        }
        double mtp_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        std::printf("[nemochonk-server] MTP loaded in %.2f s (draft_k=%d)\n", mtp_s, ctx.draft_k);
    }

    for (int gi = 0; gi < 2; ++gi) {
        cudaSetDevice(gi == 0 ? gpu0 : gpu1);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::printf("[nemochonk-server] GPU %d VRAM: %.2f / %.2f GiB used (%.2f GiB free)\n",
                    gi == 0 ? gpu0 : gpu1,
                    (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                    total_b / (1024.0 * 1024.0 * 1024.0),
                    free_b / (1024.0 * 1024.0 * 1024.0));
    }

    httplib::Server svr;
    g_svr = &svr;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    svr.Options(R"(.*)", [](const httplib::Request &, httplib::Response & res) {
        add_cors_headers(res);
        res.status = 204;
    });

    // GET /health
    svr.Get("/health", [&](const httplib::Request &, httplib::Response & res) {
        add_cors_headers(res);
        json body = {
            {"status", "ok"},
            {"model", ctx.alias},
            {"max_ctx", ctx.max_ctx},
            {"mtp", ctx.use_mtp && ctx.engine.mtp_loaded()},
            {"prefix_cache", ctx.use_prefix_cache},
            {"p2p", ctx.engine.p2p_enabled()}
        };
        res.set_content(body.dump(), "application/json");
    });

    // GET /v1/models
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & res) {
        add_cors_headers(res);
        json body = {
            {"object", "list"},
            {"data", json::array({
                {
                    {"id", ctx.alias},
                    {"object", "model"},
                    {"created", ctx.created_ts},
                    {"owned_by", "nemochonk-volta"},
                    {"max_model_len", ctx.max_ctx}
                }
            })}
        };
        res.set_content(body.dump(), "application/json");
    });

    // POST /v1/chat/completions
    svr.Post("/v1/chat/completions", [&](const httplib::Request & hreq, httplib::Response & hres) {
        add_cors_headers(hres);
        json req;
        try {
            req = json::parse(hreq.body);
        } catch (const std::exception & e) {
            hres.status = 400;
            hres.set_content(make_openai_error(std::string("Invalid JSON: ") + e.what()).dump(), "application/json");
            return;
        }

        std::string prompt_str, tpl_err;
        if (!render_mistral_chat_template(req, prompt_str, tpl_err)) {
            hres.status = 400;
            hres.set_content(make_openai_error(tpl_err, "invalid_request_error", "messages").dump(), "application/json");
            return;
        }

        std::vector<int32_t> prompt_toks = ctx.tokenize(prompt_str, /*add_special=*/true, /*parse_special=*/true);
        if (prompt_toks.empty()) {
            hres.status = 400;
            hres.set_content(make_openai_error("Tokenized prompt is empty", "invalid_request_error", "messages").dump(), "application/json");
            return;
        }
        if ((int) prompt_toks.size() >= ctx.max_ctx) {
            std::string msg = "This model's maximum context length is " + std::to_string(ctx.max_ctx) +
                              " tokens. However, your messages resulted in " + std::to_string(prompt_toks.size()) +
                              " tokens. Please reduce the length of the messages.";
            hres.status = 400;
            hres.set_content(make_openai_error(msg, "invalid_request_error", "messages", "context_length_exceeded").dump(), "application/json");
            return;
        }

        SamplingParams sp;
        std::string sp_err;
        if (!parse_sampling_params(req, ctx.max_ctx, (int) prompt_toks.size(), sp, sp_err)) {
            hres.status = 400;
            hres.set_content(make_openai_error(sp_err).dump(), "application/json");
            return;
        }

        const bool stream = req.contains("stream") && req["stream"].is_boolean() && req["stream"].get<bool>();
        const bool include_usage = req.contains("stream_options") && req["stream_options"].is_object() &&
                                   json_bool(req["stream_options"], "include_usage", false);
        const std::string req_id = gen_id("chatcmpl-");
        const int64_t created = unix_now();
        const std::string model_name = ctx.alias;

        if (!stream) {
            enum ParseState { ST_CONTENT, ST_THINK, ST_TC_NAME, ST_TC_ID, ST_TC_ARGS };
            ParseState st = ST_CONTENT;
            std::string content, reasoning;
            std::vector<ParsedToolCall> tool_calls;
            ParsedToolCall cur_tc;
            bool in_tc = false;
            bool hit_stop = false;

            GenMetrics gm;
            {
                std::lock_guard<std::mutex> lk(ctx.engine_mtx);
                gm = run_generation(ctx, prompt_toks, sp, [&](int32_t tok) -> bool {
                    if (tok == TOK_THINK_OPEN) {
                        st = ST_THINK;
                        return true;
                    }
                    if (tok == TOK_THINK_CLOSE) {
                        st = ST_CONTENT;
                        return true;
                    }
                    if (tok == TOK_TOOL_CALLS) {
                        if (in_tc) tool_calls.push_back(cur_tc);
                        cur_tc = ParsedToolCall{};
                        cur_tc.index = (int) tool_calls.size();
                        cur_tc.id = gen_id("call_", 9);
                        in_tc = true;
                        st = ST_TC_NAME;
                        return true;
                    }
                    if (tok == TOK_CALL_ID && st == ST_TC_NAME) {
                        cur_tc.id.clear();
                        st = ST_TC_ID;
                        return true;
                    }
                    if (tok == TOK_ARGS && (st == ST_TC_NAME || st == ST_TC_ID)) {
                        st = ST_TC_ARGS;
                        return true;
                    }

                    std::string piece = ctx.token_to_piece(tok, false);
                    if (st == ST_THINK) {
                        reasoning += piece;
                    } else if (st == ST_TC_NAME) {
                        cur_tc.name += piece;
                    } else if (st == ST_TC_ID) {
                        cur_tc.id += piece;
                    } else if (st == ST_TC_ARGS) {
                        cur_tc.arguments += piece;
                    } else {
                        content += piece;
                        if (!sp.stop.empty()) {
                            size_t spos = find_stop_seq(content, sp.stop);
                            if (spos != std::string::npos) {
                                content.resize(spos);
                                hit_stop = true;
                                return false;
                            }
                        }
                    }
                    return true;
                });
            }

            if (in_tc && !cur_tc.name.empty()) {
                if (cur_tc.arguments.empty()) cur_tc.arguments = "{}";
                tool_calls.push_back(cur_tc);
            }

            std::string finish_reason = "stop";
            if (!tool_calls.empty()) finish_reason = "tool_calls";
            else if (gm.hit_length && !hit_stop && !gm.hit_eos) finish_reason = "length";

            content = sanitize_utf8(content);
            reasoning = sanitize_utf8(reasoning);

            json message = {
                {"role", "assistant"},
                {"content", (content.empty() && !tool_calls.empty()) ? json(nullptr) : json(content)}
            };
            if (!reasoning.empty()) {
                message["reasoning_content"] = reasoning;
            }
            if (!tool_calls.empty()) {
                json tc_arr = json::array();
                for (const auto & tc : tool_calls) {
                    tc_arr.push_back({
                        {"id", tc.id},
                        {"type", "function"},
                        {"function", {
                            {"name", sanitize_utf8(tc.name)},
                            {"arguments", sanitize_utf8(tc.arguments)}
                        }}
                    });
                }
                message["tool_calls"] = tc_arr;
            }

            double pp_tps = gm.prompt_ms > 0.0 ? (1000.0 * gm.prompt_tokens / gm.prompt_ms) : 0.0;
            double tg_tps = (gm.decode_ms > 0.0 && gm.completion_tokens > 1)
                            ? (1000.0 * (gm.completion_tokens - 1) / gm.decode_ms) : 0.0;

            std::printf("[chat] id=%s prompt=%d gen=%d pp=%.1fms(%.1ft/s) tg=%.1fms(%.1ft/s) temp=%.2f finish=%s\n",
                        req_id.c_str(), gm.prompt_tokens, gm.completion_tokens,
                        gm.prompt_ms, pp_tps, gm.decode_ms, tg_tps, sp.temperature, finish_reason.c_str());

            json resp = {
                {"id", req_id},
                {"object", "chat.completion"},
                {"created", created},
                {"model", model_name},
                {"choices", json::array({
                    {
                        {"index", 0},
                        {"message", message},
                        {"finish_reason", finish_reason}
                    }
                })},
                {"usage", {
                    {"prompt_tokens", gm.prompt_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", gm.cached_tokens}}},
                    {"completion_tokens", gm.completion_tokens},
                    {"total_tokens", gm.prompt_tokens + gm.completion_tokens}
                }},
                {"timings", {
                    {"prompt_n", gm.prompt_tokens},
                    {"prompt_ms", gm.prompt_ms},
                    {"prompt_per_second", pp_tps},
                    {"predicted_n", gm.completion_tokens},
                    {"predicted_ms", gm.decode_ms},
                    {"predicted_per_second", tg_tps}
                }}
            };
            hres.set_content(resp.dump(), "application/json");
            return;
        }

        // Streaming SSE response
        hres.set_header("Cache-Control", "no-cache");
        hres.set_header("Connection", "keep-alive");
        hres.set_header("X-Accel-Buffering", "no");

        hres.set_chunked_content_provider("text/event-stream",
            [&ctx, prompt_toks = std::move(prompt_toks), sp, req_id, created, model_name, include_usage]
            (size_t, httplib::DataSink & sink) -> bool {
                auto send_sse = [&](const json & payload) -> bool {
                    std::string line = "data: " + payload.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                auto make_chunk = [&](const json & delta, const json & finish_reason) -> json {
                    return json{
                        {"id", req_id},
                        {"object", "chat.completion.chunk"},
                        {"created", created},
                        {"model", model_name},
                        {"choices", json::array({
                            {
                                {"index", 0},
                                {"delta", delta},
                                {"finish_reason", finish_reason}
                            }
                        })}
                    };
                };

                if (!send_sse(make_chunk(json{{"role", "assistant"}}, nullptr))) {
                    sink.done();
                    return false;
                }

                enum ParseState { ST_CONTENT, ST_THINK, ST_TC_NAME, ST_TC_ID, ST_TC_ARGS };
                ParseState st = ST_CONTENT;
                std::string utf8_content, utf8_reason, utf8_args;
                std::string stop_buf;
                const size_t holdback = sp.stop.empty() ? 0 : (max_stop_len(sp.stop) > 0 ? max_stop_len(sp.stop) - 1 : 0);
                int tc_count = 0;
                ParsedToolCall cur_tc;
                bool in_tc = false;
                bool tc_header_sent = false;
                bool hit_stop = false;
                bool client_gone = false;

                auto flush_content_str = [&](const std::string & s) -> bool {
                    if (s.empty()) return true;
                    return send_sse(make_chunk(json{{"content", sanitize_utf8(s)}}, nullptr));
                };

                GenMetrics gm;
                {
                    std::lock_guard<std::mutex> lk(ctx.engine_mtx);
                    gm = run_generation(ctx, prompt_toks, sp, [&](int32_t tok) -> bool {
                        if (tok == TOK_THINK_OPEN) {
                            st = ST_THINK;
                            return true;
                        }
                        if (tok == TOK_THINK_CLOSE) {
                            std::string rem = pop_valid_utf8(utf8_reason, true);
                            if (!rem.empty() && !send_sse(make_chunk(json{{"reasoning_content", sanitize_utf8(rem)}}, nullptr))) {
                                client_gone = true;
                                return false;
                            }
                            st = ST_CONTENT;
                            return true;
                        }
                        if (tok == TOK_TOOL_CALLS) {
                            if (in_tc) {
                                std::string rem = pop_valid_utf8(utf8_args, true);
                                if (!rem.empty() && tc_header_sent) {
                                    json td = {{"tool_calls", json::array({{{"index", cur_tc.index}, {"function", {{"arguments", sanitize_utf8(rem)}}}}})}};
                                    if (!send_sse(make_chunk(td, nullptr))) { client_gone = true; return false; }
                                }
                            }
                            cur_tc = ParsedToolCall{};
                            cur_tc.index = tc_count++;
                            cur_tc.id = gen_id("call_", 9);
                            in_tc = true;
                            tc_header_sent = false;
                            utf8_args.clear();
                            st = ST_TC_NAME;
                            return true;
                        }
                        if (tok == TOK_CALL_ID && st == ST_TC_NAME) {
                            cur_tc.id.clear();
                            st = ST_TC_ID;
                            return true;
                        }
                        if (tok == TOK_ARGS && (st == ST_TC_NAME || st == ST_TC_ID)) {
                            st = ST_TC_ARGS;
                            tc_header_sent = true;
                            json td = {
                                {"tool_calls", json::array({
                                    {
                                        {"index", cur_tc.index},
                                        {"id", cur_tc.id},
                                        {"type", "function"},
                                        {"function", {
                                            {"name", sanitize_utf8(cur_tc.name)},
                                            {"arguments", ""}
                                        }}
                                    }
                                })}
                            };
                            if (!send_sse(make_chunk(td, nullptr))) { client_gone = true; return false; }
                            return true;
                        }

                        std::string piece = ctx.token_to_piece(tok, false);
                        if (st == ST_THINK) {
                            utf8_reason += piece;
                            std::string valid = pop_valid_utf8(utf8_reason, false);
                            if (!valid.empty()) {
                                if (!send_sse(make_chunk(json{{"reasoning_content", sanitize_utf8(valid)}}, nullptr))) {
                                    client_gone = true;
                                    return false;
                                }
                            }
                        } else if (st == ST_TC_NAME) {
                            cur_tc.name += piece;
                        } else if (st == ST_TC_ID) {
                            cur_tc.id += piece;
                        } else if (st == ST_TC_ARGS) {
                            utf8_args += piece;
                            std::string valid = pop_valid_utf8(utf8_args, false);
                            if (!valid.empty()) {
                                json td = {{"tool_calls", json::array({{{"index", cur_tc.index}, {"function", {{"arguments", sanitize_utf8(valid)}}}}})}};
                                if (!send_sse(make_chunk(td, nullptr))) { client_gone = true; return false; }
                            }
                        } else {
                            utf8_content += piece;
                            std::string valid = pop_valid_utf8(utf8_content, false);
                            if (!valid.empty()) {
                                if (sp.stop.empty()) {
                                    if (!flush_content_str(valid)) { client_gone = true; return false; }
                                } else {
                                    stop_buf += valid;
                                    size_t spos = find_stop_seq(stop_buf, sp.stop);
                                    if (spos != std::string::npos) {
                                        std::string emit_s = stop_buf.substr(0, spos);
                                        stop_buf.clear();
                                        hit_stop = true;
                                        if (!emit_s.empty() && !flush_content_str(emit_s)) client_gone = true;
                                        return false;
                                    }
                                    if (stop_buf.size() > holdback) {
                                        size_t flush_n = stop_buf.size() - holdback;
                                        std::string emit_s = stop_buf.substr(0, flush_n);
                                        stop_buf.erase(0, flush_n);
                                        if (!flush_content_str(emit_s)) { client_gone = true; return false; }
                                    }
                                }
                            }
                        }
                        return true;
                    });
                }

                if (!client_gone) {
                    std::string rem_r = pop_valid_utf8(utf8_reason, true);
                    if (!rem_r.empty()) send_sse(make_chunk(json{{"reasoning_content", sanitize_utf8(rem_r)}}, nullptr));
                    std::string rem_c = pop_valid_utf8(utf8_content, true);
                    if (!rem_c.empty()) stop_buf += rem_c;
                    if (!stop_buf.empty()) {
                        size_t spos = sp.stop.empty() ? std::string::npos : find_stop_seq(stop_buf, sp.stop);
                        if (spos != std::string::npos) { stop_buf.resize(spos); hit_stop = true; }
                        if (!stop_buf.empty()) flush_content_str(stop_buf);
                    }
                    if (in_tc) {
                        if (!tc_header_sent && !cur_tc.name.empty()) {
                            json td = {
                                {"tool_calls", json::array({
                                    {
                                        {"index", cur_tc.index},
                                        {"id", cur_tc.id},
                                        {"type", "function"},
                                        {"function", {{"name", sanitize_utf8(cur_tc.name)}, {"arguments", "{}"}}}
                                    }
                                })}
                            };
                            send_sse(make_chunk(td, nullptr));
                        } else {
                            std::string rem_a = pop_valid_utf8(utf8_args, true);
                            if (!rem_a.empty()) {
                                json td = {{"tool_calls", json::array({{{"index", cur_tc.index}, {"function", {{"arguments", sanitize_utf8(rem_a)}}}}})}};
                                send_sse(make_chunk(td, nullptr));
                            }
                        }
                    }

                    std::string finish_reason = "stop";
                    if (tc_count > 0) finish_reason = "tool_calls";
                    else if (gm.hit_length && !hit_stop && !gm.hit_eos) finish_reason = "length";

                    send_sse(make_chunk(json::object(), finish_reason));

                    if (include_usage) {
                        json uchunk = {
                            {"id", req_id},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", model_name},
                            {"choices", json::array()},
                            {"usage", {
                                {"prompt_tokens", gm.prompt_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", gm.cached_tokens}}},
                                {"completion_tokens", gm.completion_tokens},
                                {"total_tokens", gm.prompt_tokens + gm.completion_tokens}
                            }}
                        };
                        send_sse(uchunk);
                    }

                    const char done_msg[] = "data: [DONE]\n\n";
                    sink.write(done_msg, sizeof(done_msg) - 1);

                    double pp_tps = gm.prompt_ms > 0.0 ? (1000.0 * gm.prompt_tokens / gm.prompt_ms) : 0.0;
                    double tg_tps = (gm.decode_ms > 0.0 && gm.completion_tokens > 1)
                                    ? (1000.0 * (gm.completion_tokens - 1) / gm.decode_ms) : 0.0;
                    std::printf("[chat-stream] id=%s prompt=%d gen=%d pp=%.1fms(%.1ft/s) tg=%.1fms(%.1ft/s) temp=%.2f finish=%s\n",
                                req_id.c_str(), gm.prompt_tokens, gm.completion_tokens,
                                gm.prompt_ms, pp_tps, gm.decode_ms, tg_tps, sp.temperature, finish_reason.c_str());
                }

                sink.done();
                return false;
            });
    });

    // POST /v1/completions
    svr.Post("/v1/completions", [&](const httplib::Request & hreq, httplib::Response & hres) {
        add_cors_headers(hres);
        json req;
        try {
            req = json::parse(hreq.body);
        } catch (const std::exception & e) {
            hres.status = 400;
            hres.set_content(make_openai_error(std::string("Invalid JSON: ") + e.what()).dump(), "application/json");
            return;
        }

        std::string prompt_str;
        if (req.contains("prompt") && req["prompt"].is_string()) {
            prompt_str = req["prompt"].get<std::string>();
        } else if (req.contains("prompt") && req["prompt"].is_array() && !req["prompt"].empty() && req["prompt"][0].is_string()) {
            prompt_str = req["prompt"][0].get<std::string>();
        } else {
            hres.status = 400;
            hres.set_content(make_openai_error("'prompt' must be a string", "invalid_request_error", "prompt").dump(), "application/json");
            return;
        }

        std::vector<int32_t> prompt_toks = ctx.tokenize(prompt_str, /*add_special=*/true, /*parse_special=*/true);
        if (prompt_toks.empty()) {
            hres.status = 400;
            hres.set_content(make_openai_error("Tokenized prompt is empty", "invalid_request_error", "prompt").dump(), "application/json");
            return;
        }
        if ((int) prompt_toks.size() >= ctx.max_ctx) {
            std::string msg = "This model's maximum context length is " + std::to_string(ctx.max_ctx) +
                              " tokens. However, your prompt resulted in " + std::to_string(prompt_toks.size()) + " tokens.";
            hres.status = 400;
            hres.set_content(make_openai_error(msg, "invalid_request_error", "prompt", "context_length_exceeded").dump(), "application/json");
            return;
        }

        SamplingParams sp;
        std::string sp_err;
        if (!parse_sampling_params(req, ctx.max_ctx, (int) prompt_toks.size(), sp, sp_err)) {
            hres.status = 400;
            hres.set_content(make_openai_error(sp_err).dump(), "application/json");
            return;
        }

        const bool stream = req.contains("stream") && req["stream"].is_boolean() && req["stream"].get<bool>();
        const bool echo = req.contains("echo") && req["echo"].is_boolean() && req["echo"].get<bool>();
        const std::string req_id = gen_id("cmpl-");
        const int64_t created = unix_now();
        const std::string model_name = ctx.alias;

        if (!stream) {
            std::string text = echo ? prompt_str : "";
            bool hit_stop = false;
            GenMetrics gm;
            {
                std::lock_guard<std::mutex> lk(ctx.engine_mtx);
                gm = run_generation(ctx, prompt_toks, sp, [&](int32_t tok) -> bool {
                    text += ctx.token_to_piece(tok, false);
                    if (!sp.stop.empty()) {
                        size_t spos = find_stop_seq(text, sp.stop);
                        if (spos != std::string::npos) {
                            text.resize(spos);
                            hit_stop = true;
                            return false;
                        }
                    }
                    return true;
                });
            }
            std::string finish_reason = (gm.hit_length && !hit_stop && !gm.hit_eos) ? "length" : "stop";
            json resp = {
                {"id", req_id},
                {"object", "text_completion"},
                {"created", created},
                {"model", model_name},
                {"choices", json::array({
                    {
                        {"text", sanitize_utf8(text)},
                        {"index", 0},
                        {"logprobs", nullptr},
                        {"finish_reason", finish_reason}
                    }
                })},
                {"usage", {
                    {"prompt_tokens", gm.prompt_tokens},
                    {"prompt_tokens_details", {{"cached_tokens", gm.cached_tokens}}},
                    {"completion_tokens", gm.completion_tokens},
                    {"total_tokens", gm.prompt_tokens + gm.completion_tokens}
                }}
            };
            hres.set_content(resp.dump(), "application/json");
            return;
        }

        hres.set_header("Cache-Control", "no-cache");
        hres.set_header("Connection", "keep-alive");
        hres.set_chunked_content_provider("text/event-stream",
            [&ctx, prompt_toks = std::move(prompt_toks), sp, req_id, created, model_name]
            (size_t, httplib::DataSink & sink) -> bool {
                auto send_sse = [&](const std::string & txt, const json & fr) -> bool {
                    json c = {
                        {"id", req_id},
                        {"object", "text_completion"},
                        {"created", created},
                        {"model", model_name},
                        {"choices", json::array({
                            {{"text", sanitize_utf8(txt)}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", fr}}
                        })}
                    };
                    std::string line = "data: " + c.dump() + "\n\n";
                    return sink.write(line.data(), line.size());
                };

                std::string utf8_buf, stop_buf;
                const size_t holdback = sp.stop.empty() ? 0 : (max_stop_len(sp.stop) > 0 ? max_stop_len(sp.stop) - 1 : 0);
                bool hit_stop = false, client_gone = false;
                GenMetrics gm;
                {
                    std::lock_guard<std::mutex> lk(ctx.engine_mtx);
                    gm = run_generation(ctx, prompt_toks, sp, [&](int32_t tok) -> bool {
                        utf8_buf += ctx.token_to_piece(tok, false);
                        std::string valid = pop_valid_utf8(utf8_buf, false);
                        if (!valid.empty()) {
                            if (sp.stop.empty()) {
                                if (!send_sse(valid, nullptr)) { client_gone = true; return false; }
                            } else {
                                stop_buf += valid;
                                size_t spos = find_stop_seq(stop_buf, sp.stop);
                                if (spos != std::string::npos) {
                                    std::string em = stop_buf.substr(0, spos);
                                    stop_buf.clear();
                                    hit_stop = true;
                                    if (!em.empty() && !send_sse(em, nullptr)) client_gone = true;
                                    return false;
                                }
                                if (stop_buf.size() > holdback) {
                                    size_t fn = stop_buf.size() - holdback;
                                    std::string em = stop_buf.substr(0, fn);
                                    stop_buf.erase(0, fn);
                                    if (!send_sse(em, nullptr)) { client_gone = true; return false; }
                                }
                            }
                        }
                        return true;
                    });
                }
                if (!client_gone) {
                    std::string rem = pop_valid_utf8(utf8_buf, true);
                    if (!rem.empty()) stop_buf += rem;
                    if (!stop_buf.empty()) {
                        size_t spos = sp.stop.empty() ? std::string::npos : find_stop_seq(stop_buf, sp.stop);
                        if (spos != std::string::npos) { stop_buf.resize(spos); hit_stop = true; }
                        if (!stop_buf.empty()) send_sse(stop_buf, nullptr);
                    }
                    std::string fr = (gm.hit_length && !hit_stop && !gm.hit_eos) ? "length" : "stop";
                    send_sse("", fr);
                    const char done_msg[] = "data: [DONE]\n\n";
                    sink.write(done_msg, sizeof(done_msg) - 1);
                }
                sink.done();
                return false;
            });
    });

    std::printf("[nemochonk-server] Listening on http://%s:%d (model=%s, max_ctx=%d, mtp=%s)\n",
                host.c_str(), port, ctx.alias.c_str(), ctx.max_ctx,
                (ctx.use_mtp && ctx.engine.mtp_loaded()) ? "ON" : "OFF");

    if (!svr.listen(host.c_str(), port)) {
        std::fprintf(stderr, "[nemochonk-server] Failed to bind %s:%d\n", host.c_str(), port);
        llama_vocab_free(ctx.vocab);
        return 1;
    }

    llama_vocab_free(ctx.vocab);
    return 0;
}
