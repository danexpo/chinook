#include "fn/runtime/symbolic_draft.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using fn::runtime::symbolic_drafter;
using fn::runtime::symbolic_tokenizer;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        std::exit(1);
    }
}

// Deterministic greedy-longest-match subword tokenizer simulating BPE pieces,
// including cross-boundary merges like "\n    " to exercise BPE boundary alignment & fallback.
class mock_bpe_tokenizer {
  public:
    mock_bpe_tokenizer() {
        // Reserve 0..255 for raw single bytes so any UTF-8 string is representable
        id_to_piece_.resize(256);
        for (int i = 0; i < 256; ++i) {
            id_to_piece_[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
        }
        // Add common multi-char code subwords and BPE cross-newline merges
        const char * merges[] = {
            "\n    ", "\n        ", "    ", "        ",
            "return ", "def ", "class ", "struct ", "func ", "function ", "export ",
            "const ", "uint64_t ", "int32_t ", "size_t ", "self.", "this.", "->", "::", ":=",
            "```python\n", "```cpp\n", "```typescript\n", "```go\n", "```",
            "timeout", "bytes", "context", "Context", "Config", "Metrics", "Handler",
            "total", "count", "value", "result", "error", "string", "number", "bool",
        };
        for (const char * m : merges) {
            add_piece(m);
        }
    }

    symbolic_tokenizer make_callbacks() const {
        symbolic_tokenizer cb;
        cb.token_to_piece = [this](int32_t id) -> std::string {
            if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) {
                return "";
            }
            return id_to_piece_[static_cast<size_t>(id)];
        };
        cb.encode = [this](const std::string & text) -> std::vector<int32_t> {
            return encode(text);
        };
        return cb;
    }

    std::vector<int32_t> encode(const std::string & text) const {
        std::vector<int32_t> out;
        size_t i = 0;
        while (i < text.size()) {
            int32_t best_id = static_cast<unsigned char>(text[i]);
            size_t best_len = 1;
            const size_t max_try = std::min<size_t>(max_piece_len_, text.size() - i);
            for (size_t len = max_try; len >= 2; --len) {
                auto it = piece_to_id_.find(text.substr(i, len));
                if (it != piece_to_id_.end()) {
                    best_id = it->second;
                    best_len = len;
                    break;
                }
            }
            out.push_back(best_id);
            i += best_len;
        }
        return out;
    }

  private:
    void add_piece(const std::string & p) {
        if (piece_to_id_.find(p) != piece_to_id_.end()) {
            return;
        }
        const int32_t id = static_cast<int32_t>(id_to_piece_.size());
        id_to_piece_.push_back(p);
        piece_to_id_[p] = id;
        max_piece_len_ = std::max(max_piece_len_, p.size());
    }

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    size_t max_piece_len_ = 1;
};

struct sim_result {
    int64_t rounds = 0;
    int64_t proposals = 0;
    int64_t accepted = 0;
    int64_t disengagements = 0;
    int64_t bpe_fallbacks = 0;
    int64_t max_single_proposal = 0;
    bool disengaged = false;
    std::string rule_kind;
    bool exact_output_match = false;
};

// Simulates Chinook's exact greedy W=7 decode loop with zero future leakage.
sim_result run_decode_sim(const mock_bpe_tokenizer & tok,
                          const std::string & prompt,
                          const std::string & target_output,
                          int32_t max_w = 7,
                          bool enabled = true) {
    symbolic_drafter drafter;
    drafter.set_tokenizer(tok.make_callbacks());
    drafter.set_enabled(enabled);

    const std::vector<int32_t> prompt_toks = tok.encode(prompt);
    const std::vector<int32_t> target_toks = tok.encode(target_output);
    drafter.on_prompt_ready(prompt_toks);

    std::vector<int32_t> ledger = prompt_toks;
    size_t pos = 0;
    int64_t max_prop = 0;

    // Bootstrap emits target_toks[0]
    if (!target_toks.empty()) {
        ledger.push_back(target_toks[0]);
        pos = 1;
    }

    while (pos < target_toks.size()) {
        const int32_t rem = static_cast<int32_t>(target_toks.size() - pos);
        const int32_t w = std::min(max_w, rem);
        int32_t prop[8] = {};
        const int32_t n = drafter.propose(ledger, w, prop);
        if (n > 0) {
            max_prop = std::max<int64_t>(max_prop, n);
            int32_t acc = 0;
            while (acc < n && pos + static_cast<size_t>(acc) < target_toks.size() &&
                   prop[acc] == target_toks[pos + static_cast<size_t>(acc)]) {
                ++acc;
            }
            drafter.observe_round(n, acc);
            // Commit acc accepted proposals + 1 correction/bonus token (if within target length)
            const size_t step_emit = std::min<size_t>(static_cast<size_t>(acc + 1), target_toks.size() - pos);
            for (size_t k = 0; k < step_emit; ++k) {
                ledger.push_back(target_toks[pos + k]);
            }
            pos += step_emit;
        } else {
            // Non-symbolic step (would be lookup or MTP): advance 1 token
            ledger.push_back(target_toks[pos]);
            ++pos;
        }
    }

    sim_result res;
    const auto & st = drafter.stats();
    res.rounds = st.rounds;
    res.proposals = st.proposals;
    res.accepted = st.accepted;
    res.disengagements = st.disengagements;
    res.bpe_fallbacks = st.bpe_fallbacks;
    res.max_single_proposal = max_prop;
    res.disengaged = st.disengaged;
    res.rule_kind = st.rule_kind;
    res.exact_output_match = (ledger.size() == prompt_toks.size() + target_toks.size()) &&
                             std::equal(target_toks.begin(), target_toks.end(),
                                        ledger.begin() + static_cast<std::ptrdiff_t>(prompt_toks.size()));
    return res;
}

// ---------------------------------------------------------------------------
// Mechanical Refactor Tests (17 positive cases)
// ---------------------------------------------------------------------------

void test_mechanical_cases(const mock_bpe_tokenizer & tok) {
    int passed = 0;

    // M1: Python symbol_rename (function + call sites + f-string interpolation)
    {
        const std::string prompt =
            "Rename `calc_tax` to `compute_levy`:\n```python\n"
            "def calc_tax(amount: float, rate: float) -> float:\n"
            "    return amount * rate\n"
            "\n"
            "def invoice_line(price: float) -> str:\n"
            "    t = calc_tax(price, 0.05)\n"
            "    extra = calc_tax(price, 0.02)\n"
            "    return f\"total={price + t + extra} tax={calc_tax(price, 0.05)}\"\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def compute_levy(amount: float, rate: float) -> float:\n"
            "    return amount * rate\n"
            "\n"
            "def invoice_line(price: float) -> str:\n"
            "    t = compute_levy(price, 0.05)\n"
            "    extra = compute_levy(price, 0.02)\n"
            "    return f\"total={price + t + extra} tax={compute_levy(price, 0.05)}\"\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && r.max_single_proposal == 7 &&
                  !r.disengaged && r.rule_kind == "symbol_rename",
              "M1 Python symbol_rename + f-string");
        ++passed;
    }

    // M2: C++ symbol_rename (preserving string literals)
    {
        const std::string prompt =
            "Rename `parse_hdr` to `decode_header`:\n```cpp\n"
            "#include <cstdint>\n"
            "int32_t parse_hdr(const uint8_t * p, int32_t n) {\n"
            "    if (n < 4) return -1;\n"
            "    return static_cast<int32_t>(p[0]);\n"
            "}\n"
            "int32_t run_all(const uint8_t * a, const uint8_t * b) {\n"
            "    const char * tag = \"parse_hdr\";\n"
            "    int32_t x = parse_hdr(a, 8);\n"
            "    int32_t y = parse_hdr(b, 8);\n"
            "    return tag[0] ? x + y : 0;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "#include <cstdint>\n"
            "int32_t decode_header(const uint8_t * p, int32_t n) {\n"
            "    if (n < 4) return -1;\n"
            "    return static_cast<int32_t>(p[0]);\n"
            "}\n"
            "int32_t run_all(const uint8_t * a, const uint8_t * b) {\n"
            "    const char * tag = \"parse_hdr\";\n"
            "    int32_t x = decode_header(a, 8);\n"
            "    int32_t y = decode_header(b, 8);\n"
            "    return tag[0] ? x + y : 0;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M2 C++ symbol_rename preserves string literal");
        ++passed;
    }

    // M3: TypeScript symbol_rename (+ template literal + comment preservation)
    {
        const std::string prompt =
            "```typescript\n"
            "export function fetchItem(id: string): string {\n"
            "    // fetchItem helper\n"
            "    return `item:${id}`;\n"
            "}\n"
            "export function loadPair(a: string, b: string): string {\n"
            "    const x = fetchItem(a);\n"
            "    const y = fetchItem(b);\n"
            "    return `${x}|${y}|${fetchItem(a)}`;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "export function loadRecord(id: string): string {\n"
            "    // fetchItem helper\n"
            "    return `item:${id}`;\n"
            "}\n"
            "export function loadPair(a: string, b: string): string {\n"
            "    const x = loadRecord(a);\n"
            "    const y = loadRecord(b);\n"
            "    return `${x}|${y}|${loadRecord(a)}`;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M3 TS symbol_rename + template literal + comment");
        ++passed;
    }

    // M4: Go symbol_rename
    {
        const std::string prompt =
            "```go\n"
            "package store\n"
            "\n"
            "func ReadRow(id int64) int64 {\n"
            "    return id * 2\n"
            "}\n"
            "\n"
            "func SumRows(a int64, b int64) int64 {\n"
            "    x := ReadRow(a)\n"
            "    y := ReadRow(b)\n"
            "    return x + y + ReadRow(a + b)\n"
            "}\n"
            "```\n";
        const std::string out =
            "```go\n"
            "package store\n"
            "\n"
            "func LoadEntry(id int64) int64 {\n"
            "    return id * 2\n"
            "}\n"
            "\n"
            "func SumRows(a int64, b int64) int64 {\n"
            "    x := LoadEntry(a)\n"
            "    y := LoadEntry(b)\n"
            "    return x + y + LoadEntry(a + b)\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M4 Go symbol_rename");
        ++passed;
    }

    // M5: Python field_rename (self.old_field -> self.new_field)
    {
        const std::string prompt =
            "```python\n"
            "class Buffer:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self.max_cap = cap\n"
            "        self.used = 0\n"
            "\n"
            "    def free(self) -> int:\n"
            "        return self.max_cap - self.used\n"
            "\n"
            "    def full(self) -> bool:\n"
            "        return self.used >= self.max_cap\n"
            "```\n";
        const std::string out =
            "```python\n"
            "class Buffer:\n"
            "    def __init__(self, cap: int) -> None:\n"
            "        self.capacity = cap\n"
            "        self.used = 0\n"
            "\n"
            "    def free(self) -> int:\n"
            "        return self.capacity - self.used\n"
            "\n"
            "    def full(self) -> bool:\n"
            "        return self.used >= self.capacity\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "field_rename",
              "M5 Python self.field rename");
        ++passed;
    }

    // M6: C++ staggered two-field struct rename (.tx_bytes / ->tx_bytes & .rx_bytes / ->rx_bytes)
    {
        const std::string prompt =
            "```cpp\n"
            "struct NetStats {\n"
            "    uint64_t tx_bytes = 0;\n"
            "    uint64_t rx_bytes = 0;\n"
            "};\n"
            "uint64_t total(const NetStats & s) {\n"
            "    return s.tx_bytes + s.rx_bytes;\n"
            "}\n"
            "void add(NetStats * p, uint64_t a, uint64_t b) {\n"
            "    p->tx_bytes += a;\n"
            "    p->rx_bytes += b;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "struct NetStats {\n"
            "    uint64_t bytes_sent = 0;\n"
            "    uint64_t bytes_recv = 0;\n"
            "};\n"
            "uint64_t total(const NetStats & s) {\n"
            "    return s.bytes_sent + s.bytes_recv;\n"
            "}\n"
            "void add(NetStats * p, uint64_t a, uint64_t b) {\n"
            "    p->bytes_sent += a;\n"
            "    p->bytes_recv += b;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds >= 3 && r.accepted * 10 >= r.proposals * 8 && !r.disengaged &&
                  r.rule_kind == "field_rename",
              "M6 C++ staggered two-field struct rename");
        ++passed;
    }

    // M7: TypeScript field_rename (this.expiresAt -> this.deadlineMs)
    {
        const std::string prompt =
            "```typescript\n"
            "export class Entry {\n"
            "    expiresAt: number;\n"
            "    value: string;\n"
            "    constructor(t: number, v: string) {\n"
            "        this.expiresAt = t;\n"
            "        this.value = v;\n"
            "    }\n"
            "    expired(now: number): boolean {\n"
            "        return now >= this.expiresAt;\n"
            "    }\n"
            "    remaining(now: number): number {\n"
            "        return this.expiresAt - now;\n"
            "    }\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "export class Entry {\n"
            "    deadlineMs: number;\n"
            "    value: string;\n"
            "    constructor(t: number, v: string) {\n"
            "        this.deadlineMs = t;\n"
            "        this.value = v;\n"
            "    }\n"
            "    expired(now: number): boolean {\n"
            "        return now >= this.deadlineMs;\n"
            "    }\n"
            "    remaining(now: number): number {\n"
            "        return this.deadlineMs - now;\n"
            "    }\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M7 TS field_rename");
        ++passed;
    }

    // M8: Go struct field rename
    {
        const std::string prompt =
            "```go\n"
            "package retry\n"
            "type Policy struct {\n"
            "    MaxRetries int\n"
            "    BaseMs int\n"
            "}\n"
            "func ShouldRetry(p Policy, n int) bool {\n"
            "    return n < p.MaxRetries\n"
            "}\n"
            "func Remaining(p Policy, n int) int {\n"
            "    return p.MaxRetries - n\n"
            "}\n"
            "```\n";
        const std::string out =
            "```go\n"
            "package retry\n"
            "type Policy struct {\n"
            "    MaxAttempts int\n"
            "    BaseMs int\n"
            "}\n"
            "func ShouldRetry(p Policy, n int) bool {\n"
            "    return n < p.MaxAttempts\n"
            "}\n"
            "func Remaining(p Policy, n int) int {\n"
            "    return p.MaxAttempts - n\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M8 Go field_rename");
        ++passed;
    }

    // M9: External struct member-only rename (must NOT rename unrelated local variable of same name)
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t score(const Cfg * c, int32_t timeout) {\n"
            "    int32_t a = c->timeout + timeout;\n"
            "    int32_t b = c->timeout * 2;\n"
            "    return a + b + c->timeout;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t score(const Cfg * c, int32_t timeout) {\n"
            "    int32_t a = c->timeout_ms + timeout;\n"
            "    int32_t b = c->timeout_ms * 2;\n"
            "    return a + b + c->timeout_ms;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "field_rename",
              "M9 Member-only field_rename preserves local variable");
        ++passed;
    }

    // M10: Python sig_reorder (swap 2 params + rewrite all call sites)
    {
        const std::string prompt =
            "```python\n"
            "def send_msg(dst: str, body: str, prio: int) -> int:\n"
            "    return len(dst) + len(body) + prio\n"
            "\n"
            "def dispatch_all() -> int:\n"
            "    a = send_msg(\"alpha\", \"hello\", 1)\n"
            "    b = send_msg(\"beta\", \"world\", 2)\n"
            "    c = send_msg(\"gamma\", \"done\", 3)\n"
            "    return a + b + c\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def send_msg(body: str, dst: str, prio: int) -> int:\n"
            "    return len(dst) + len(body) + prio\n"
            "\n"
            "def dispatch_all() -> int:\n"
            "    a = send_msg(\"hello\", \"alpha\", 1)\n"
            "    b = send_msg(\"world\", \"beta\", 2)\n"
            "    c = send_msg(\"done\", \"gamma\", 3)\n"
            "    return a + b + c\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_reorder",
              "M10 Python sig_reorder");
        ++passed;
    }

    // M11: C++ sig_add with call-site arg insertion
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size) {\n"
            "    return size;\n"
            "}\n"
            "int32_t make_all() {\n"
            "    int32_t a = alloc_buf(64);\n"
            "    int32_t b = alloc_buf(128);\n"
            "    int32_t c = alloc_buf(256);\n"
            "    int32_t d = alloc_buf(512);\n"
            "    return a + b + c + d;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size, int32_t align) {\n"
            "    return size + align;\n"
            "}\n"
            "int32_t make_all() {\n"
            "    int32_t a = alloc_buf(64, 16);\n"
            "    int32_t b = alloc_buf(128, 16);\n"
            "    int32_t c = alloc_buf(256, 16);\n"
            "    int32_t d = alloc_buf(512, 16);\n"
            "    return a + b + c + d;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_add",
              "M11 C++ sig_add + call-site insertion");
        ++passed;
    }

    // M12: Go sig_add with transitive wrapper propagation (ctx context.Context)
    {
        const std::string prompt =
            "```go\n"
            "package api\n"
            "func queryDB(id int64) string {\n"
            "    return \"ok\"\n"
            "}\n"
            "func getUser(id int64) string {\n"
            "    return queryDB(id)\n"
            "}\n"
            "func getProfile(id int64) string {\n"
            "    return getUser(id)\n"
            "}\n"
            "func getSummary(id int64) string {\n"
            "    return getProfile(id)\n"
            "}\n"
            "```\n";
        const std::string out =
            "```go\n"
            "package api\n"
            "func queryDB(ctx context.Context, id int64) string {\n"
            "    return \"ok\"\n"
            "}\n"
            "func getUser(ctx context.Context, id int64) string {\n"
            "    return queryDB(ctx, id)\n"
            "}\n"
            "func getProfile(ctx context.Context, id int64) string {\n"
            "    return getUser(ctx, id)\n"
            "}\n"
            "func getSummary(ctx context.Context, id int64) string {\n"
            "    return getProfile(ctx, id)\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_add",
              "M12 Go sig_add wrapper propagation");
        ++passed;
    }

    // M13: TypeScript sig_add with default parameter (call sites unchanged)
    {
        const std::string prompt =
            "```typescript\n"
            "export function request(url: string): string {\n"
            "    return url;\n"
            "}\n"
            "export function fetchAll(): string {\n"
            "    const a = request(\"/a\");\n"
            "    const b = request(\"/b\");\n"
            "    return a + b;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "export function request(url: string, timeoutMs: number = 5000): string {\n"
            "    return url;\n"
            "}\n"
            "export function fetchAll(): string {\n"
            "    const a = request(\"/a\");\n"
            "    const b = request(\"/b\");\n"
            "    return a + b;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_add",
              "M13 TS sig_add default param");
        ++passed;
    }

    // M14: Reasoning / intro prose preamble before fenced code block + closing fence at EOF
    {
        const std::string prompt =
            "Rename `old_sum` to `new_sum`:\n```python\n"
            "def old_sum(xs: list) -> int:\n"
            "    return sum(xs)\n"
            "def run() -> int:\n"
            "    a = old_sum([1, 2])\n"
            "    b = old_sum([3, 4])\n"
            "    return a + b + old_sum([5])\n"
            "```\n";
        const std::string out =
            "Sure! Here is the refactored code:\n\n"
            "```python\n"
            "def new_sum(xs: list) -> int:\n"
            "    return sum(xs)\n"
            "def run() -> int:\n"
            "    a = new_sum([1, 2])\n"
            "    b = new_sum([3, 4])\n"
            "    return a + b + new_sum([5])\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M14 Intro prose preamble + closing fence EOF");
        ++passed;
    }

    // M15: Explicit BPE cross-boundary merge fallback test ('\n' committed alone before '    ')
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def caller(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    b = old_fn(a)\n"
            "    return old_fn(b)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        // Deliberately emit raw '\n' token (byte 10) at the end of line 3 instead of merged '\n    '
        std::vector<int32_t> prefix = tok.encode(
            "```python\n"
            "def new_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def caller(v: int) -> int:");
        prefix.push_back(static_cast<int32_t>('\n')); // raw newline causes merge with next "    "
        int32_t prop[7] = {};
        const int32_t n = drafter.propose_from_output(prefix, 7, prop);
        check(n == 7 && drafter.stats().bpe_fallbacks >= 1,
              "M15 BPE cross-boundary merge triggers clean fallback");
        // Verify decoded proposal begins with "    a = new_fn(v)"
        std::string dec;
        auto cb = tok.make_callbacks();
        for (int32_t j = 0; j < n; ++j) {
            dec += cb.token_to_piece(prop[j]);
        }
        check(std::string("    a = new_fn(v)").rfind(dec, 0) == 0 && dec.size() >= 10,
              "M15 fallback proposal text matches exact prefix: got '" + dec + "'");
        ++passed;
    }

    // M16: Truncate / rewind safety
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    return old_fn(a)\n"
            "```\n";
        const auto ptoks = tok.encode(prompt);
        drafter.on_prompt_ready(ptoks);
        auto ledger = ptoks;
        const auto out1 = tok.encode("```python\ndef new_fn(x: int) -> int:\n    return x + 1\n");
        ledger.insert(ledger.end(), out1.begin(), out1.end());
        int32_t prop[7] = {};
        check(drafter.propose(ledger, 7, prop) > 0, "M16 propose before truncate");
        const auto out2 = tok.encode(" + 1\n");
        // Truncate back by out2.size() tokens and re-append
        ledger.resize(ledger.size() - out2.size());
        drafter.on_truncate(ledger.size());
        ledger.insert(ledger.end(), out2.begin(), out2.end());
        check(drafter.propose(ledger, 7, prop) > 0, "M16 propose recovers after truncate");
        ++passed;
    }

    // M17: Unfenced prompt & unfenced output code
    {
        const std::string prompt =
            "def old_step(n: int) -> int:\n"
            "    return n + 1\n"
            "def work(k: int) -> int:\n"
            "    a = old_step(k)\n"
            "    b = old_step(a)\n"
            "    return old_step(b)\n";
        const std::string out =
            "def next_step(n: int) -> int:\n"
            "    return n + 1\n"
            "def work(k: int) -> int:\n"
            "    a = next_step(k)\n"
            "    b = next_step(a)\n"
            "    return next_step(b)\n";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M17 Unfenced prompt + unfenced output");
        ++passed;
    }

    // M18: Blank-line boundary (\n\n and PEP 8 \n\n\n) must NOT propose a duplicate '\n'
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "\n"
            "\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    return old_fn(a)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        // Stop right after the first blank line
        const auto out1 = tok.encode("```python\ndef new_fn(x: int) -> int:\n    return x + 1\n\n");
        int32_t prop[7] = {};
        const int32_t n1 = drafter.propose_from_output(out1, 7, prop);
        std::string dec1;
        auto cb = tok.make_callbacks();
        for (int32_t j = 0; j < n1; ++j) {
            dec1 += cb.token_to_piece(prop[j]);
        }
        check(n1 > 0 && dec1.rfind("\ndef run", 0) == 0,
              "M18a single blank line proposes second blank line then def run: got '" + dec1 + "'");
        // Stop right after both PEP 8 blank lines
        const auto out2 = tok.encode("```python\ndef new_fn(x: int) -> int:\n    return x + 1\n\n\n");
        const int32_t n2 = drafter.propose_from_output(out2, 7, prop);
        std::string dec2;
        for (int32_t j = 0; j < n2; ++j) {
            dec2 += cb.token_to_piece(prop[j]);
        }
        check(n2 > 0 && dec2.rfind("def run", 0) == 0,
              "M18b double blank line proposes def run directly (no duplicate newline): got '" + dec2 + "'");
        ++passed;
    }

    // M19: Empty fenced block and inline backticks in prompt must not corrupt indexing
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "Ignore inline ```snippet``` and empty block:\n"
            "```\n"
            "```\n"
            "Real code:\n"
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    return old_fn(a)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        check(drafter.num_indexed_blocks() == 1, "M19 empty fence + inline backticks index only the real block");
        const std::string out =
            "```python\n"
            "def new_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = new_fn(v)\n"
            "    return new_fn(a)\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M19 decode after empty fence");
        ++passed;
    }

    // M20: Python f-string escaped braces {{old_fn}} must NOT be renamed while {old_fn(v)} IS renamed
    {
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> str:\n"
            "    a = old_fn(v)\n"
            "    b = old_fn(a)\n"
            "    return f\"{{old_fn}}={old_fn(b)}\"\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def new_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> str:\n"
            "    a = new_fn(v)\n"
            "    b = new_fn(a)\n"
            "    return f\"{{old_fn}}={new_fn(b)}\"\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged,
              "M20 Python f-string escaped braces preserved");
        ++passed;
    }

    // M21: C++ sig_add with forward declaration + later definition header (must insert param_decl, not call_arg_expr)
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size);\n"
            "int32_t make_all() {\n"
            "    int32_t a = alloc_buf(64);\n"
            "    int32_t b = alloc_buf(128);\n"
            "    return a + b;\n"
            "}\n"
            "int32_t alloc_buf(int32_t size) {\n"
            "    return size;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size, int32_t align);\n"
            "int32_t make_all() {\n"
            "    int32_t a = alloc_buf(64, 16);\n"
            "    int32_t b = alloc_buf(128, 16);\n"
            "    return a + b;\n"
            "}\n"
            "int32_t alloc_buf(int32_t size, int32_t align) {\n"
            "    return size;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_add",
              "M21 C++ sig_add forward decl + definition header");
        ++passed;
    }

    // M22: TypeScript method starting with control-flow prefix (formatName) + partial-file rewrite
    {
        const std::string prompt =
            "```typescript\n"
            "export class Formatter {\n"
            "    formatName(first: string, last: string): string {\n"
            "        return first + last;\n"
            "    }\n"
            "    renderAll(): string {\n"
            "        const a = this.formatName(\"Ada\", \"Lovelace\");\n"
            "        const b = this.formatName(\"Grace\", \"Hopper\");\n"
            "        return a + b;\n"
            "    }\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "    formatName(last: string, first: string): string {\n"
            "        return first + last;\n"
            "    }\n"
            "    renderAll(): string {\n"
            "        const a = this.formatName(\"Lovelace\", \"Ada\");\n"
            "        const b = this.formatName(\"Hopper\", \"Grace\");\n"
            "        return a + b;\n"
            "    }\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.exact_output_match && r.rounds > 0 && r.accepted == r.proposals && !r.disengaged &&
                  r.rule_kind == "sig_reorder",
              "M22 TS formatName method + partial-file rewrite");
        ++passed;
    }

    std::printf("Mechanical refactor tests: %d/%d passed\n", passed, passed);
}

// ---------------------------------------------------------------------------
// Negative-Control & Anti-False-Positive Tests (22 negative cases)
// ---------------------------------------------------------------------------

void test_negative_controls(const mock_bpe_tokenizer & tok) {
    int passed = 0;

    // N1: Pure English prose
    {
        const std::string prompt = "Explain how hash tables resolve collisions using open addressing.\n";
        const std::string out =
            "Open addressing stores all entries directly inside the bucket array.\n"
            "When a collision occurs, the algorithm probes subsequent slots until an empty slot is found.\n"
            "Linear probing checks consecutive indices while quadratic probing increases the step size.\n";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N1 pure prose must not trigger");
        ++passed;
    }

    // N2: Markdown explanation with headings & bullet points referencing code
    {
        const std::string prompt =
            "Review this code:\n```python\n"
            "def fetch_data(url: str) -> str:\n"
            "    return url\n"
            "def run() -> str:\n"
            "    a = fetch_data(\"x\")\n"
            "    return fetch_data(a)\n"
            "```\n";
        const std::string out =
            "## Code Review\n"
            "- `fetch_data` currently returns the URL verbatim without making a request.\n"
            "- Consider adding error handling and retries.\n"
            "- Rename `fetch_data` to `load_data` if it reads from cache.\n";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N2 markdown review prose must not trigger");
        ++passed;
    }

    // N3: JSON key rename (must NOT trigger on pure JSON)
    {
        const std::string prompt =
            "Update config:\n```json\n"
            "{\n"
            "  \"old_port\": 8080,\n"
            "  \"host\": \"127.0.0.1\",\n"
            "  \"old_port\": 8081,\n"
            "  \"old_port\": 8082\n"
            "}\n"
            "```\n";
        const std::string out =
            "```json\n"
            "{\n"
            "  \"listen_port\": 8080,\n"
            "  \"host\": \"127.0.0.1\",\n"
            "  \"listen_port\": 8081,\n"
            "  \"listen_port\": 8082\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N3 JSON block must not trigger");
        ++passed;
    }

    // N4: Comment-only rewrite in C++
    {
        const std::string prompt =
            "```cpp\n"
            "// compute sum\n"
            "int32_t add(int32_t a, int32_t b) {\n"
            "    // return sum\n"
            "    return a + b;\n"
            "}\n"
            "// end sum\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "// compute total\n"
            "int32_t add(int32_t a, int32_t b) {\n"
            "    // return total\n"
            "    return a + b;\n"
            "}\n"
            "// end total\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N4 comment-only diff must not trigger");
        ++passed;
    }

    // N5: Python logic / control-flow edit (inserting validation if)
    {
        const std::string prompt =
            "```python\n"
            "def divide(a: float, b: float) -> float:\n"
            "    return a / b\n"
            "def run() -> float:\n"
            "    x = divide(10.0, 2.0)\n"
            "    return divide(x, 5.0)\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def divide(a: float, b: float) -> float:\n"
            "    if b == 0.0:\n"
            "        return 0.0\n"
            "    return a / b\n"
            "def run() -> float:\n"
            "    x = divide(10.0, 2.0)\n"
            "    return divide(x, 5.0)\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N5 control-flow insertion must not trigger");
        ++passed;
    }

    // N6: C++ loop rewrite (for -> while)
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t sum_arr(const int32_t * a, int32_t n) {\n"
            "    int32_t s = 0;\n"
            "    for (int32_t i = 0; i < n; ++i) {\n"
            "        s += a[i];\n"
            "    }\n"
            "    return s;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t sum_arr(const int32_t * a, int32_t n) {\n"
            "    int32_t s = 0;\n"
            "    int32_t i = 0;\n"
            "    while (i < n) {\n"
            "        s += a[i];\n"
            "        ++i;\n"
            "    }\n"
            "    return s;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N6 C++ loop rewrite must not trigger");
        ++passed;
    }

    // N7: Lookalike first-line field rename followed by algorithmic rewrite (ctrl_ts_rate_limiter pattern!)
    {
        const std::string prompt =
            "```typescript\n"
            "export class RateLimiter {\n"
            "    private readonly windowMs: number;\n"
            "    private windowStartMs: number = 0;\n"
            "    private count: number = 0;\n"
            "    constructor(windowMs: number) {\n"
            "        this.windowMs = windowMs;\n"
            "    }\n"
            "    allow(now: number): boolean {\n"
            "        if (now - this.windowStartMs >= this.windowMs) {\n"
            "            this.windowStartMs = now;\n"
            "            this.count = 0;\n"
            "        }\n"
            "        return this.count < 10;\n"
            "    }\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "export class RateLimiter {\n"
            "    private readonly refillPerSec: number;\n"
            "    private tokens: number = 10;\n"
            "    private lastTs: number = 0;\n"
            "    constructor(refillPerSec: number) {\n"
            "        this.refillPerSec = refillPerSec;\n"
            "    }\n"
            "    allow(now: number): boolean {\n"
            "        const dt = (now - this.lastTs) / 1000;\n"
            "        this.tokens = Math.min(10, this.tokens + dt * this.refillPerSec);\n"
            "        this.lastTs = now;\n"
            "        if (this.tokens >= 1) {\n"
            "            this.tokens -= 1;\n"
            "            return true;\n"
            "        }\n"
            "        return false;\n"
            "    }\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        // Either 0 rounds, or at most 2 rounds before abstaining/disengaging immediately
        check(r.rounds <= 2, "N7 lookalike first-line rewrite must incur <= 2 rounds");
        ++passed;
    }

    // N8: C++ semantic error-handling migration (bool -> Status)
    {
        const std::string prompt =
            "```cpp\n"
            "bool check_magic(const uint8_t * p) {\n"
            "    if (p == nullptr) return false;\n"
            "    return true;\n"
            "}\n"
            "bool check_len(int32_t n) {\n"
            "    if (n < 4) return false;\n"
            "    return true;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "Status check_magic(const uint8_t * p) {\n"
            "    if (p == nullptr) return Status::Invalid;\n"
            "    return Status::Ok;\n"
            "}\n"
            "Status check_len(int32_t n) {\n"
            "    if (n < 4) return Status::Invalid;\n"
            "    return Status::Ok;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N8 C++ semantic bool->Status migration must not trigger");
        ++passed;
    }

    // N9: Python semantic error-handling migration (Optional -> raise)
    {
        const std::string prompt =
            "```python\n"
            "from typing import Optional\n"
            "def parse_port(raw: str) -> Optional[int]:\n"
            "    if not raw.isdigit():\n"
            "        return None\n"
            "    return int(raw)\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def parse_port(raw: str) -> int:\n"
            "    if not raw.isdigit():\n"
            "        raise ValueError(\"bad port\")\n"
            "    return int(raw)\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N9 Python Optional->raise migration must not trigger");
        ++passed;
    }

    // N10: Variable rename combined with semantic arithmetic rewrite
    {
        const std::string prompt =
            "```python\n"
            "def calc(alpha: int, beta: int) -> int:\n"
            "    x = alpha + beta\n"
            "    y = alpha + 1\n"
            "    z = alpha + 2\n"
            "    return x + y + z\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def calc(gamma: int, beta: int) -> int:\n"
            "    x = gamma * beta - 3\n"
            "    y = gamma * 2 + 5\n"
            "    z = gamma * 3 + 7\n"
            "    return x - y + z\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds <= 1, "N10 rename + semantic rewrite must not keep firing");
        ++passed;
    }

    // N11: Inserted multi-line validation block
    {
        const std::string prompt =
            "```go\n"
            "package auth\n"
            "func Login(user string) bool {\n"
            "    return len(user) > 0\n"
            "}\n"
            "```\n";
        const std::string out =
            "```go\n"
            "package auth\n"
            "func Login(user string) bool {\n"
            "    if user == \"\" {\n"
            "        return false\n"
            "    }\n"
            "    if len(user) > 64 {\n"
            "        return false\n"
            "    }\n"
            "    return len(user) > 0\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N11 multi-line validation insertion must not trigger");
        ++passed;
    }

    // N12: Non-trivial code deletion
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t run(int32_t x) {\n"
            "    int32_t a = x + 1;\n"
            "    int32_t b = a * 2;\n"
            "    int32_t c = b - 3;\n"
            "    return c;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t run(int32_t x) {\n"
            "    return x;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N12 non-trivial code deletion must not trigger");
        ++passed;
    }

    // N13: Completely unrelated new function in output
    {
        const std::string prompt =
            "```python\n"
            "def foo(a: int) -> int:\n"
            "    return a + 1\n"
            "def bar(b: int) -> int:\n"
            "    return foo(b) + foo(b + 1)\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def fib(n: int) -> int:\n"
            "    if n <= 1:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N13 unrelated new function must not trigger");
        ++passed;
    }

    // N14: Tiny 2-line prompt snippet (too small to index)
    {
        const std::string prompt =
            "```python\n"
            "x = old_val + 1\n"
            "y = old_val + 2\n"
            "```\n";
        const std::string out =
            "```python\n"
            "x = new_val + 1\n"
            "y = new_val + 2\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N14 tiny 2-line snippet must not trigger");
        ++passed;
    }

    // N15: Keyword substitution attempt (const -> let)
    {
        const std::string prompt =
            "```typescript\n"
            "export function work(): number {\n"
            "    const a = 1;\n"
            "    const b = 2;\n"
            "    const c = 3;\n"
            "    return a + b + c;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```typescript\n"
            "export function work(): number {\n"
            "    let a = 1;\n"
            "    let b = 2;\n"
            "    let c = 3;\n"
            "    return a + b + c;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N15 keyword substitution must not trigger");
        ++passed;
    }

    // N16: Single-letter loop variable rename (i -> j)
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t sum(int32_t n) {\n"
            "    int32_t acc = 0;\n"
            "    int32_t i = 0;\n"
            "    acc += i;\n"
            "    acc += i + 1;\n"
            "    acc += i + 2;\n"
            "    return acc;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t sum(int32_t n) {\n"
            "    int32_t acc = 0;\n"
            "    int32_t j = 0;\n"
            "    acc += j;\n"
            "    acc += j + 1;\n"
            "    acc += j + 2;\n"
            "    return acc;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N16 1-letter identifier rename must not trigger");
        ++passed;
    }

    // N17: Closed code fence followed by prose explanation (must NOT propose after closing ```)
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    return old_fn(a)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        const auto out = tok.encode(
            "```python\n"
            "def new_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "```\n"
            "I renamed old_fn to new_fn above.\n");
        int32_t prop[7] = {};
        check(drafter.propose_from_output(out, 7, prop) == 0, "N17 closed fence + prose must not propose");
        ++passed;
    }

    // N18: Disengagement guard A: 2 consecutive misses (accepted == 0 twice) immediately disengages
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    b = old_fn(a)\n"
            "    return old_fn(b)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        const auto out = tok.encode("```python\ndef new_fn(x: int) -> int:\n    return x + 1\n");
        int32_t prop[7] = {};
        check(drafter.propose_from_output(out, 7, prop) == 7, "N18 triggers initially");
        drafter.observe_round(7, 0);
        check(!drafter.disengaged(), "N18 still active after 1 miss");
        drafter.observe_round(7, 0);
        check(drafter.disengaged() && drafter.stats().disengagements == 1, "N18 disengages after 2 consecutive misses");
        check(drafter.propose_from_output(out, 7, prop) == 0, "N18 stays silent after disengagement");
        ++passed;
    }

    // N19: Disengagement guard B: rolling acceptance < 25% over 3 rounds disengages even without 2 consecutive 0s
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    b = old_fn(a)\n"
            "    return old_fn(b)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        const auto out = tok.encode("```python\ndef new_fn(x: int) -> int:\n    return x + 1\n");
        int32_t prop[7] = {};
        check(drafter.propose_from_output(out, 7, prop) == 7, "N19 triggers initially");
        drafter.observe_round(7, 1); // 1/7
        check(!drafter.disengaged(), "N19 round 1");
        drafter.observe_round(7, 1); // 2/14
        check(!drafter.disengaged(), "N19 round 2");
        drafter.observe_round(7, 1); // 3/21 = 14.3% < 25%
        check(drafter.disengaged() && drafter.stats().disengagements == 1,
              "N19 disengages on rolling acceptance < 25% over 3 rounds");
        check(drafter.propose_from_output(out, 7, prop) == 0, "N19 stays silent after disengagement");
        ++passed;
    }

    // N20: Staggered 1 miss followed by healthy accept does NOT falsely disengage
    {
        symbolic_drafter drafter;
        drafter.set_tokenizer(tok.make_callbacks());
        drafter.set_enabled(true);
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    b = old_fn(a)\n"
            "    return old_fn(b)\n"
            "```\n";
        drafter.on_prompt_text_ready(prompt);
        drafter.observe_round(7, 0); // 1 miss
        drafter.observe_round(7, 7); // full hit -> consecutive_misses reset
        drafter.observe_round(7, 6); // 13/21 = 61.9% >= 25%
        check(!drafter.disengaged() && drafter.stats().disengagements == 0,
              "N20 single miss + full hits stays engaged");
        ++passed;
    }

    // N21: Default OFF behavior (enabled=false produces 0 proposals)
    {
        const std::string prompt =
            "```python\n"
            "def old_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = old_fn(v)\n"
            "    return old_fn(a)\n"
            "```\n";
        const std::string out =
            "```python\n"
            "def new_fn(x: int) -> int:\n"
            "    return x + 1\n"
            "def run(v: int) -> int:\n"
            "    a = new_fn(v)\n"
            "    return new_fn(a)\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out, 7, /*enabled=*/false);
        check(r.rounds == 0 && r.proposals == 0, "N21 disabled drafter must produce 0 proposals");
        ++passed;
    }

    // N22: Multi-file prompt with explanatory prose output
    {
        const std::string prompt =
            "File A:\n```cpp\n"
            "struct A { int32_t x = 0; };\n"
            "int32_t get_a(const A & a) { return a.x; }\n"
            "int32_t use_a(const A & a) { return get_a(a) + get_a(a); }\n"
            "```\n"
            "File B:\n```python\n"
            "def get_b(v: int) -> int:\n"
            "    return v * 2\n"
            "def use_b(v: int) -> int:\n"
            "    return get_b(v) + get_b(v)\n"
            "```\n";
        const std::string out =
            "Both File A and File B define simple accessor helpers.\n"
            "File A uses C++ references while File B uses Python functions.\n"
            "No edits were requested so both files can stay as written.\n";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N22 multi-file prompt with prose output must not trigger");
        ++passed;
    }

    // N23: sig_add call-site edit mixed with control-flow / ternary logic must NOT trigger
    {
        const std::string prompt =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size) {\n"
            "    return size;\n"
            "}\n"
            "int32_t make_all(bool ok) {\n"
            "    int32_t a = alloc_buf(64);\n"
            "    int32_t b = alloc_buf(128);\n"
            "    return a + b;\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "int32_t alloc_buf(int32_t size, int32_t align) {\n"
            "    return size + align;\n"
            "}\n"
            "int32_t make_all(bool ok) {\n"
            "    int32_t a = ok ? alloc_buf(64, 16) : 0; if (a < 0) return -1;\n"
            "    int32_t b = ok ? alloc_buf(128, 16) : 0; if (b < 0) return -1;\n"
            "    return a + b;\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N23 sig_add call-site with extra control-flow edit must not trigger");
        ++passed;
    }

    // N24: C++ qualified call std::printf(...) must NOT be indexed as a declared function
    {
        const std::string prompt =
            "```cpp\n"
            "void log_vals(int32_t a, int32_t b) {\n"
            "    std::printf(\"%d\", a);\n"
            "    std::printf(\"%d\", b);\n"
            "    std::printf(\"%d\", a + b);\n"
            "}\n"
            "```\n";
        const std::string out =
            "```cpp\n"
            "void log_vals(int32_t a, int32_t b) {\n"
            "    std::fprintf(stderr, \"%d\", a);\n"
            "    std::fprintf(stderr, \"%d\", b);\n"
            "    std::fprintf(stderr, \"%d\", a + b);\n"
            "}\n"
            "```";
        const auto r = run_decode_sim(tok, prompt, out);
        check(r.rounds == 0, "N24 C++ qualified call edit must not trigger");
        ++passed;
    }

    std::printf("Negative-control tests:    %d/%d passed\n", passed, passed);
}

} // namespace

int main() {
    mock_bpe_tokenizer tok;
    test_mechanical_cases(tok);
    test_negative_controls(tok);
    std::printf("ALL fnfl-symbolic-draft-test CHECKS PASSED\n");
    return 0;
}
