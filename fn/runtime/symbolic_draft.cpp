#include "fn/runtime/symbolic_draft.h"

#include <algorithm>
#include <cctype>
#include <cstring>

namespace fn::runtime {

const char * symbolic_rule_name(symbolic_rule_kind k) {
    switch (k) {
        case symbolic_rule_kind::none:
            return "none";
        case symbolic_rule_kind::symbol_rename:
            return "symbol_rename";
        case symbolic_rule_kind::field_rename:
            return "field_rename";
        case symbolic_rule_kind::sig_reorder:
            return "sig_reorder";
        case symbolic_rule_kind::sig_add:
            return "sig_add";
    }
    return "none";
}

namespace {

enum class tok_kind : uint8_t {
    ws,
    ident,
    num,
    str,
    fstr,
    comment,
    op,
    other,
};

struct lex_tok {
    tok_kind kind;
    std::string text;
};

inline bool is_ident_start(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_ident_cont(unsigned char c) {
    return is_ident_start(c) || (c >= '0' && c <= '9');
}

inline bool is_ws_char(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string trim_copy(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && is_ws_char(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && is_ws_char(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

std::string lower_copy(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

bool starts_with(const std::string & s, const char * pfx) {
    const size_t n = std::strlen(pfx);
    return s.size() >= n && s.compare(0, n, pfx) == 0;
}

bool ends_with(const std::string & s, const char * sfx) {
    const size_t n = std::strlen(sfx);
    return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

std::vector<std::string> split_lines_strip_cr(const std::string & text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            std::string line = text.substr(pos);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            out.push_back(std::move(line));
            break;
        }
        std::string line = text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        out.push_back(std::move(line));
        pos = nl + 1;
        if (pos == text.size()) {
            break;
        }
    }
    return out;
}

// Like split_lines_strip_cr, but treats '\n' as a separator so a trailing '\n'
// (from an already-completed blank line whose own terminator was sliced off) produces a trailing "".
std::vector<std::string> split_completed_lines_strip_cr(const std::string & text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (true) {
        const size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) {
            std::string line = text.substr(pos);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            out.push_back(std::move(line));
            break;
        }
        std::string line = text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        out.push_back(std::move(line));
        pos = nl + 1;
    }
    return out;
}

const std::unordered_set<std::string> & keywords_for(symbolic_lang lang) {
    static const std::unordered_set<std::string> k_py = {
        "False", "None", "True", "and", "as", "assert", "async", "await", "break",
        "class", "continue", "def", "del", "elif", "else", "except", "finally",
        "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
        "int", "str", "float", "bool", "dict", "list", "set", "tuple", "object",
    };
    static const std::unordered_set<std::string> k_cpp = {
        "auto", "bool", "break", "case", "catch", "char", "class", "const", "constexpr",
        "continue", "default", "delete", "do", "double", "else", "enum", "explicit",
        "false", "float", "for", "if", "inline", "int", "long", "namespace", "new",
        "nullptr", "private", "protected", "public", "return", "short", "signed",
        "sizeof", "static", "static_cast", "struct", "switch", "template", "this",
        "throw", "true", "try", "typedef", "typename", "unsigned", "using", "virtual",
        "void", "while", "size_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
        "int32_t", "int64_t", "std", "noexcept", "override", "final",
    };
    static const std::unordered_set<std::string> k_ts = {
        "as", "async", "await", "boolean", "break", "case", "catch", "class", "const",
        "constructor", "continue", "default", "else", "enum", "export", "extends",
        "false", "finally", "for", "from", "function", "if", "implements", "import",
        "in", "interface", "let", "new", "null", "number", "of", "private", "protected",
        "public", "readonly", "return", "static", "string", "super", "switch", "this",
        "throw", "true", "try", "type", "typeof", "undefined", "unknown", "var", "void",
        "while",
    };
    static const std::unordered_set<std::string> k_go = {
        "break", "case", "chan", "const", "continue", "default", "defer", "else",
        "fallthrough", "for", "func", "go", "goto", "if", "import", "interface", "map",
        "package", "range", "return", "select", "struct", "switch", "type", "var",
        "string", "int", "int64", "int32", "uint32", "uint64", "bool", "error", "any",
        "nil", "true", "false",
    };
    static const std::unordered_set<std::string> k_empty;
    switch (lang) {
        case symbolic_lang::python:
            return k_py;
        case symbolic_lang::cpp:
            return k_cpp;
        case symbolic_lang::typescript:
            return k_ts;
        case symbolic_lang::go:
            return k_go;
        case symbolic_lang::unknown:
            return k_empty;
    }
    return k_empty;
}

bool is_keyword(symbolic_lang lang, const std::string & id) {
    const auto & kw = keywords_for(lang);
    return kw.find(id) != kw.end();
}

bool is_control_flow_kw(const std::string & id) {
    static const std::unordered_set<std::string> k_cf = {
        "if", "elif", "else", "for", "while", "switch", "case",
        "break", "continue", "try", "except", "catch", "throw", "raise",
    };
    return k_cf.find(id) != k_cf.end();
}

std::vector<lex_tok> lex_line(const std::string & line, symbolic_lang lang) {
    std::vector<lex_tok> out;
    const size_t n = line.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (is_ws_char(c)) {
            const size_t start = i;
            while (i < n && is_ws_char(static_cast<unsigned char>(line[i]))) {
                ++i;
            }
            out.push_back({tok_kind::ws, line.substr(start, i - start)});
            continue;
        }
        // Comments
        if (c == '/' && i + 1 < n && line[i + 1] == '/') {
            out.push_back({tok_kind::comment, line.substr(i)});
            break;
        }
        if (c == '#' && lang == symbolic_lang::python) {
            out.push_back({tok_kind::comment, line.substr(i)});
            break;
        }
        // Python f-strings: f"..." or f'...'
        if (lang == symbolic_lang::python && (c == 'f' || c == 'F') && i + 1 < n &&
            (line[i + 1] == '"' || line[i + 1] == '\'')) {
            const char q = line[i + 1];
            const size_t start = i;
            i += 2;
            while (i < n) {
                if (line[i] == '\\' && i + 1 < n) {
                    i += 2;
                    continue;
                }
                if (line[i] == q) {
                    ++i;
                    break;
                }
                ++i;
            }
            out.push_back({tok_kind::fstr, line.substr(start, i - start)});
            continue;
        }
        // String / char / template literals
        if (c == '"' || c == '\'' || c == '`') {
            const char q = static_cast<char>(c);
            const size_t start = i++;
            while (i < n) {
                if (line[i] == '\\' && i + 1 < n) {
                    i += 2;
                    continue;
                }
                if (line[i] == q) {
                    ++i;
                    break;
                }
                ++i;
            }
            out.push_back({tok_kind::str, line.substr(start, i - start)});
            continue;
        }
        // Identifiers
        if (is_ident_start(c)) {
            const size_t start = i++;
            while (i < n && is_ident_cont(static_cast<unsigned char>(line[i]))) {
                ++i;
            }
            out.push_back({tok_kind::ident, line.substr(start, i - start)});
            continue;
        }
        // Numbers
        if (c >= '0' && c <= '9') {
            const size_t start = i;
            if (c == '0' && i + 1 < n && (line[i + 1] == 'x' || line[i + 1] == 'X')) {
                i += 2;
                while (i < n && std::isxdigit(static_cast<unsigned char>(line[i]))) {
                    ++i;
                }
            } else {
                while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) {
                    ++i;
                }
                if (i < n && line[i] == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(line[i + 1]))) {
                    ++i;
                    while (i < n && std::isdigit(static_cast<unsigned char>(line[i]))) {
                        ++i;
                    }
                }
            }
            while (i < n && (line[i] == 'u' || line[i] == 'U' || line[i] == 'l' || line[i] == 'L' ||
                             line[i] == 'f' || line[i] == 'F')) {
                ++i;
            }
            out.push_back({tok_kind::num, line.substr(start, i - start)});
            continue;
        }
        // Two-char operators
        if (i + 1 < n) {
            const char c1 = line[i];
            const char c2 = line[i + 1];
            const bool two = (c1 == '=' && (c2 == '=' || c2 == '>')) ||
                             (c1 == '!' && c2 == '=') ||
                             (c1 == '<' && c2 == '=') ||
                             (c1 == '>' && c2 == '=') ||
                             (c1 == '-' && (c2 == '>' || c2 == '=')) ||
                             (c1 == ':' && (c2 == ':' || c2 == '=')) ||
                             (c1 == '+' && c2 == '=') ||
                             (c1 == '*' && c2 == '=') ||
                             (c1 == '/' && c2 == '=') ||
                             (c1 == '?' && c2 == '?') ||
                             (c1 == '&' && c2 == '&') ||
                             (c1 == '|' && c2 == '|');
            if (two) {
                out.push_back({tok_kind::op, line.substr(i, 2)});
                i += 2;
                continue;
            }
        }
        // Single-char punctuation/operators
        if (std::strchr("(){}[].,:;+-*/%&|^~!<>?=#@", static_cast<char>(c)) != nullptr) {
            out.push_back({tok_kind::op, line.substr(i, 1)});
            ++i;
            continue;
        }
        out.push_back({tok_kind::other, line.substr(i, 1)});
        ++i;
    }
    return out;
}

std::vector<lex_tok> lex_non_ws(const std::string & line, symbolic_lang lang) {
    std::vector<lex_tok> all = lex_line(line, lang);
    std::vector<lex_tok> out;
    out.reserve(all.size());
    for (auto & t : all) {
        if (t.kind != tok_kind::ws) {
            out.push_back(std::move(t));
        }
    }
    return out;
}

int find_top_level_char(const std::string & s, char ch) {
    int depth = 0;
    char in_q = 0;
    for (size_t idx = 0; idx < s.size(); ++idx) {
        const char c = s[idx];
        if (in_q != 0) {
            if (c == '\\' && idx + 1 < s.size()) {
                ++idx;
                continue;
            }
            if (c == in_q) {
                in_q = 0;
            }
            continue;
        }
        if (c == '\'' || c == '"') {
            in_q = c;
        } else if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            depth = std::max(0, depth - 1);
        } else if (c == ch && depth == 0) {
            return static_cast<int>(idx);
        }
    }
    return -1;
}

std::string replace_ident_in_line(const std::string & line,
                                  const std::unordered_map<std::string, std::string> & rename_map,
                                  const std::unordered_map<std::string, std::string> & member_rename_map,
                                  symbolic_lang lang);

std::string replace_in_braces(const std::string & s,
                              const std::unordered_map<std::string, std::string> & rename_map,
                              const std::unordered_map<std::string, std::string> & member_rename_map,
                              bool dollar_brace) {
    std::string out;
    out.reserve(s.size() + 16);
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        if (dollar_brace && i + 1 < n && s[i] == '$' && s[i + 1] == '{') {
            int depth = 1;
            size_t j = i + 2;
            while (j < n && depth > 0) {
                if (s[j] == '{') {
                    ++depth;
                } else if (s[j] == '}') {
                    --depth;
                }
                ++j;
            }
            if (depth == 0 && j >= i + 3) {
                const std::string inner = s.substr(i + 2, j - (i + 2) - 1);
                out += "${";
                out += replace_ident_in_line(inner, rename_map, member_rename_map, symbolic_lang::typescript);
                out += "}";
                i = j;
                continue;
            }
        } else if (!dollar_brace && s[i] == '{' && i + 1 < n && s[i + 1] == '{') {
            out += "{{";
            i += 2;
            continue;
        } else if (!dollar_brace && s[i] == '{') {
            int depth = 1;
            size_t j = i + 1;
            while (j < n && depth > 0) {
                if (s[j] == '{') {
                    ++depth;
                } else if (s[j] == '}') {
                    --depth;
                }
                ++j;
            }
            if (depth == 0 && j >= i + 2) {
                const std::string inner = s.substr(i + 1, j - (i + 1) - 1);
                const int colon = find_top_level_char(inner, ':');
                out += "{";
                if (colon >= 0) {
                    out += replace_ident_in_line(inner.substr(0, static_cast<size_t>(colon)),
                                                 rename_map, member_rename_map, symbolic_lang::python);
                    out += inner.substr(static_cast<size_t>(colon));
                } else {
                    out += replace_ident_in_line(inner, rename_map, member_rename_map, symbolic_lang::python);
                }
                out += "}";
                i = j;
                continue;
            }
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string replace_ident_in_line(const std::string & line,
                                  const std::unordered_map<std::string, std::string> & rename_map,
                                  const std::unordered_map<std::string, std::string> & member_rename_map,
                                  symbolic_lang lang) {
    if (rename_map.empty() && member_rename_map.empty()) {
        return line;
    }
    const std::vector<lex_tok> toks = lex_line(line, lang);
    std::string out;
    out.reserve(line.size() + 16);
    std::string prev_non_ws_op;
    bool prev_is_member_op = false;
    for (const auto & tk : toks) {
        if (tk.kind == tok_kind::ws) {
            out += tk.text;
            continue;
        }
        if (tk.kind == tok_kind::ident) {
            if (prev_is_member_op) {
                auto mit = member_rename_map.find(tk.text);
                if (mit != member_rename_map.end()) {
                    out += mit->second;
                    prev_is_member_op = false;
                    continue;
                }
            }
            auto it = rename_map.find(tk.text);
            if (it != rename_map.end()) {
                out += it->second;
            } else {
                out += tk.text;
            }
            prev_is_member_op = false;
        } else if (tk.kind == tok_kind::fstr && lang == symbolic_lang::python) {
            out += replace_in_braces(tk.text, rename_map, member_rename_map, false);
            prev_is_member_op = false;
        } else if (tk.kind == tok_kind::str && lang == symbolic_lang::typescript && !tk.text.empty() &&
                   tk.text[0] == '`') {
            out += replace_in_braces(tk.text, rename_map, member_rename_map, true);
            prev_is_member_op = false;
        } else {
            out += tk.text;
            prev_is_member_op = (tk.kind == tok_kind::op && (tk.text == "." || tk.text == "->"));
        }
    }
    return out;
}

std::vector<std::string> split_top_level_args(const std::string & arg_str) {
    std::vector<std::string> args;
    if (trim_copy(arg_str).empty()) {
        return args;
    }
    int depth = 0;
    char in_q = 0;
    bool esc = false;
    size_t start = 0;
    for (size_t i = 0; i < arg_str.size(); ++i) {
        const char c = arg_str[i];
        if (esc) {
            esc = false;
            continue;
        }
        if (in_q != 0) {
            if (c == '\\') {
                esc = true;
            } else if (c == in_q) {
                in_q = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'' || c == '`') {
            in_q = c;
        } else if (c == '(' || c == '[' || c == '{') {
            ++depth;
        } else if (c == ')' || c == ']' || c == '}') {
            depth = std::max(0, depth - 1);
        } else if (c == ',' && depth == 0) {
            args.push_back(trim_copy(arg_str.substr(start, i - start)));
            start = i + 1;
        }
    }
    const std::string tail = trim_copy(arg_str.substr(start));
    if (!tail.empty()) {
        args.push_back(tail);
    }
    return args;
}

std::string extract_param_name(const std::string & param, symbolic_lang lang) {
    std::string p = trim_copy(param);
    if (p.empty()) {
        return "";
    }
    if (lang == symbolic_lang::python) {
        const size_t eq = p.find('=');
        if (eq != std::string::npos) {
            p = p.substr(0, eq);
        }
        const size_t col = p.find(':');
        if (col != std::string::npos) {
            p = p.substr(0, col);
        }
        p = trim_copy(p);
        while (!p.empty() && p.front() == '*') {
            p.erase(p.begin());
        }
        return p;
    }
    if (lang == symbolic_lang::typescript) {
        const size_t eq = p.find('=');
        if (eq != std::string::npos) {
            p = p.substr(0, eq);
        }
        const size_t col = p.find(':');
        if (col != std::string::npos) {
            p = p.substr(0, col);
        }
        p = trim_copy(p);
        if (!p.empty() && p.back() == '?') {
            p.pop_back();
        }
        if (starts_with(p, "...")) {
            p = p.substr(3);
        }
        return trim_copy(p);
    }
    if (lang == symbolic_lang::go) {
        // e.g., `ctx context.Context` -> `ctx`
        size_t i = 0;
        while (i < p.size() && !is_ws_char(static_cast<unsigned char>(p[i]))) {
            ++i;
        }
        return p.substr(0, i);
    }
    if (lang == symbolic_lang::cpp) {
        const size_t eq = p.find('=');
        if (eq != std::string::npos) {
            p = trim_copy(p.substr(0, eq));
        }
        // Last identifier in declaration
        std::string last_id;
        for (const auto & tk : lex_non_ws(p, symbolic_lang::cpp)) {
            if (tk.kind == tok_kind::ident) {
                last_id = tk.text;
            }
        }
        return last_id;
    }
    return p;
}

bool parse_func_header(const std::string & line, symbolic_lang lang, symbolic_func_header & out) {
    const std::string s = trim_copy(line);
    if (s.empty()) {
        return false;
    }
    std::string name;
    size_t open_idx = std::string::npos;

    if (lang == symbolic_lang::python) {
        const auto toks = lex_non_ws(s, lang);
        size_t idx = 0;
        if (idx < toks.size() && toks[idx].kind == tok_kind::ident && toks[idx].text == "async") {
            ++idx;
        }
        if (idx + 2 >= toks.size() || toks[idx].kind != tok_kind::ident || toks[idx].text != "def" ||
            toks[idx + 1].kind != tok_kind::ident || toks[idx + 2].text != "(") {
            return false;
        }
        name = toks[idx + 1].text;
        const size_t def_pos = line.find("def");
        const size_t name_pos = line.find(name, def_pos + 3);
        open_idx = line.find('(', name_pos + name.size());
    } else if (lang == symbolic_lang::go) {
        const auto toks = lex_non_ws(s, lang);
        if (toks.size() < 3 || toks[0].kind != tok_kind::ident || toks[0].text != "func") {
            return false;
        }
        size_t idx = 1;
        // Optional receiver: func (r *Recv) Name(
        if (idx < toks.size() && toks[idx].text == "(") {
            int d = 1;
            ++idx;
            while (idx < toks.size() && d > 0) {
                if (toks[idx].text == "(") {
                    ++d;
                } else if (toks[idx].text == ")") {
                    --d;
                }
                ++idx;
            }
        }
        if (idx + 1 >= toks.size() || toks[idx].kind != tok_kind::ident || toks[idx + 1].text != "(") {
            return false;
        }
        name = toks[idx].text;
        size_t search_from = line.find("func") + 4;
        if (toks[1].text == "(") {
            const size_t close_recv = line.find(')', search_from);
            if (close_recv != std::string::npos) {
                search_from = close_recv + 1;
            }
        }
        const size_t name_pos = line.find(name, search_from);
        if (name_pos == std::string::npos) {
            return false;
        }
        open_idx = line.find('(', name_pos + name.size());
    } else if (lang == symbolic_lang::typescript) {
        const size_t lp = s.find('(');
        if (lp == std::string::npos) {
            return false;
        }
        if (s.substr(0, lp).find('=') != std::string::npos) {
            return false;
        }
        if (!(ends_with(s, "{") || s.find("function ") != std::string::npos || s.find("):") != std::string::npos)) {
            return false;
        }
        const auto toks = lex_non_ws(s.substr(0, lp), lang);
        if (toks.empty() ||
            (toks[0].kind == tok_kind::ident && (is_control_flow_kw(toks[0].text) || toks[0].text == "return"))) {
            return false;
        }
        size_t idx = 0;
        while (idx < toks.size() && toks[idx].kind == tok_kind::ident &&
               (toks[idx].text == "export" || toks[idx].text == "async" || toks[idx].text == "function" ||
                toks[idx].text == "public" || toks[idx].text == "private" || toks[idx].text == "protected" ||
                toks[idx].text == "static")) {
            ++idx;
        }
        if (idx >= toks.size() || toks[idx].kind != tok_kind::ident) {
            return false;
        }
        name = toks[idx].text;
        if (is_keyword(lang, name)) {
            return false;
        }
        const size_t name_pos = line.find(name);
        open_idx = line.find('(', name_pos + name.size());
    } else if (lang == symbolic_lang::cpp) {
        if (starts_with(s, "#") || starts_with(s, "//")) {
            return false;
        }
        if (!(ends_with(s, "{") || ends_with(s, ";"))) {
            return false;
        }
        const size_t lp = line.find('(');
        if (lp == std::string::npos) {
            return false;
        }
        const std::string before = trim_copy(line.substr(0, lp));
        if (before.find('=') != std::string::npos || before.find('.') != std::string::npos ||
            before.find("->") != std::string::npos) {
            return false;
        }
        const auto toks = lex_non_ws(before, lang);
        if (toks.size() < 2 || toks.back().kind != tok_kind::ident) {
            return false;
        }
        if (toks[0].kind == tok_kind::ident && (is_control_flow_kw(toks[0].text) || toks[0].text == "return")) {
            return false;
        }
        // Walk past any qualified name (e.g. Foo::bar); a declaration/definition still needs a return type before it.
        // This rejects qualified call statements like `std::printf("hi");`.
        size_t name_start = toks.size() - 1;
        while (name_start >= 2 && toks[name_start - 1].text == "::" && toks[name_start - 2].kind == tok_kind::ident) {
            name_start -= 2;
        }
        if (name_start == 0) {
            return false;
        }
        name = toks.back().text;
        if (is_keyword(lang, name)) {
            return false;
        }
        open_idx = lp;
    } else {
        return false;
    }

    if (open_idx == std::string::npos) {
        return false;
    }

    // Find matching ')'
    int depth = 0;
    char in_q = 0;
    bool esc = false;
    size_t close_idx = std::string::npos;
    for (size_t i = open_idx; i < line.size(); ++i) {
        const char c = line[i];
        if (esc) {
            esc = false;
            continue;
        }
        if (in_q != 0) {
            if (c == '\\') {
                esc = true;
            } else if (c == in_q) {
                in_q = 0;
            }
            continue;
        }
        if (c == '"' || c == '\'' || c == '`') {
            in_q = c;
        } else if (c == '(') {
            ++depth;
        } else if (c == ')') {
            --depth;
            if (depth == 0) {
                close_idx = i;
                break;
            }
        }
    }
    if (close_idx == std::string::npos) {
        return false;
    }

    out = symbolic_func_header();
    out.name = name;
    out.open_idx = open_idx;
    out.close_idx = close_idx;
    out.prefix = line.substr(0, open_idx);
    out.suffix = line.substr(close_idx + 1);
    const std::string inner = line.substr(open_idx + 1, close_idx - open_idx - 1);
    out.params_raw = split_top_level_args(inner);
    out.param_names.reserve(out.params_raw.size());
    for (const auto & pr : out.params_raw) {
        out.param_names.push_back(extract_param_name(pr, lang));
    }

    // Extract normalized return type
    const std::string suf_trim = trim_copy(out.suffix);
    if (lang == symbolic_lang::python) {
        const size_t arrow = suf_trim.find("->");
        if (arrow != std::string::npos) {
            std::string rt = trim_copy(suf_trim.substr(arrow + 2));
            if (!rt.empty() && rt.back() == ':') {
                rt.pop_back();
            }
            out.ret_type = trim_copy(rt);
        }
    } else if (lang == symbolic_lang::typescript) {
        if (!suf_trim.empty() && suf_trim.front() == ':') {
            std::string rt = trim_copy(suf_trim.substr(1));
            if (!rt.empty() && rt.back() == '{') {
                rt.pop_back();
            }
            out.ret_type = trim_copy(rt);
        }
    } else if (lang == symbolic_lang::go) {
        std::string rt = suf_trim;
        if (!rt.empty() && rt.back() == '{') {
            rt.pop_back();
        }
        out.ret_type = trim_copy(rt);
    } else if (lang == symbolic_lang::cpp) {
        std::string pre_trim = trim_copy(out.prefix);
        if (pre_trim.size() >= name.size() && pre_trim.compare(pre_trim.size() - name.size(), name.size(), name) == 0) {
            out.ret_type = trim_copy(pre_trim.substr(0, pre_trim.size() - name.size()));
        }
    }
    return true;
}

struct call_site {
    size_t open_idx = 0;
    size_t close_idx = 0;
    std::vector<std::string> args;
};

std::vector<call_site> find_calls_in_line(const std::string & line, const std::string & fn_name, symbolic_lang lang) {
    std::vector<call_site> calls;
    if (fn_name.empty()) {
        return calls;
    }
    // Walk character positions while skipping strings & comments
    const size_t n = line.size();
    char in_q = 0;
    bool esc = false;
    size_t i = 0;
    while (i < n) {
        const char c = line[i];
        if (esc) {
            esc = false;
            ++i;
            continue;
        }
        if (in_q != 0) {
            if (c == '\\') {
                esc = true;
            } else if (c == in_q) {
                in_q = 0;
            }
            ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && line[i + 1] == '/') {
            break;
        }
        if (c == '#' && lang == symbolic_lang::python) {
            break;
        }
        if (c == '"' || c == '\'' || c == '`') {
            in_q = c;
            ++i;
            continue;
        }
        if (is_ident_start(static_cast<unsigned char>(c))) {
            const size_t start = i++;
            while (i < n && is_ident_cont(static_cast<unsigned char>(line[i]))) {
                ++i;
            }
            if (i - start == fn_name.size() && line.compare(start, fn_name.size(), fn_name) == 0) {
                size_t k = i;
                // Optional generic `<...>` (TS/C++)
                if (k < n && line[k] == '<') {
                    int gd = 1;
                    size_t g = k + 1;
                    while (g < n && gd > 0) {
                        if (line[g] == '<') {
                            ++gd;
                        } else if (line[g] == '>') {
                            --gd;
                        }
                        ++g;
                    }
                    if (gd == 0) {
                        k = g;
                    }
                }
                while (k < n && (line[k] == ' ' || line[k] == '\t')) {
                    ++k;
                }
                if (k < n && line[k] == '(') {
                    const size_t open_idx = k;
                    int depth = 0;
                    char q2 = 0;
                    bool e2 = false;
                    size_t close_idx = std::string::npos;
                    for (size_t j = open_idx; j < n; ++j) {
                        const char ch = line[j];
                        if (e2) {
                            e2 = false;
                            continue;
                        }
                        if (q2 != 0) {
                            if (ch == '\\') {
                                e2 = true;
                            } else if (ch == q2) {
                                q2 = 0;
                            }
                            continue;
                        }
                        if (ch == '"' || ch == '\'' || ch == '`') {
                            q2 = ch;
                        } else if (ch == '(') {
                            ++depth;
                        } else if (ch == ')') {
                            --depth;
                            if (depth == 0) {
                                close_idx = j;
                                break;
                            }
                        }
                    }
                    if (close_idx != std::string::npos && close_idx > open_idx) {
                        call_site cs;
                        cs.open_idx = open_idx;
                        cs.close_idx = close_idx;
                        cs.args = split_top_level_args(line.substr(open_idx + 1, close_idx - open_idx - 1));
                        calls.push_back(std::move(cs));
                        i = close_idx + 1;
                        continue;
                    }
                }
            }
            continue;
        }
        ++i;
    }
    return calls;
}

symbolic_lang parse_lang_hint(const std::string & hint) {
    const std::string h = lower_copy(trim_copy(hint));
    if (h == "python" || h == "py") {
        return symbolic_lang::python;
    }
    if (h == "cpp" || h == "c++" || h == "cc" || h == "cxx" || h == "hpp" || h == "h" || h == "c") {
        return symbolic_lang::cpp;
    }
    if (h == "typescript" || h == "ts" || h == "tsx" || h == "javascript" || h == "js" || h == "jsx") {
        return symbolic_lang::typescript;
    }
    if (h == "go" || h == "golang") {
        return symbolic_lang::go;
    }
    return symbolic_lang::unknown;
}

symbolic_lang detect_language(const std::vector<std::string> & lines) {
    int py = 0, cpp = 0, ts = 0, go = 0;
    for (const auto & ln : lines) {
        const std::string s = trim_copy(ln);
        if (starts_with(s, "def ") || starts_with(s, "async def ") || s.find("self.") != std::string::npos) {
            py += 3;
        }
        if (starts_with(s, "from ") && s.find(" import ") != std::string::npos) {
            py += 2;
        }
        if (starts_with(s, "#include") || s.find("std::") != std::string::npos ||
            s.find("->") != std::string::npos || starts_with(s, "struct ") ||
            s.find("uint64_t") != std::string::npos || s.find("int32_t") != std::string::npos) {
            cpp += 3;
        }
        if (starts_with(s, "export ") || starts_with(s, "interface ") ||
            s.find("readonly ") != std::string::npos || s.find("function ") != std::string::npos ||
            s.find("=>") != std::string::npos || s.find("const ") != std::string::npos) {
            ts += 2;
        }
        if (starts_with(s, "func ") || starts_with(s, "package ") || s.find(":=") != std::string::npos ||
            (starts_with(s, "type ") && s.find(" struct") != std::string::npos)) {
            go += 3;
        }
    }
    const int best = std::max({py, cpp, ts, go});
    if (best < 2) {
        return symbolic_lang::unknown;
    }
    if (py == best) {
        return symbolic_lang::python;
    }
    if (cpp == best) {
        return symbolic_lang::cpp;
    }
    if (ts == best) {
        return symbolic_lang::typescript;
    }
    return symbolic_lang::go;
}

bool is_json_or_prose_block(const std::vector<std::string> & lines, symbolic_lang lang) {
    int non_empty = 0;
    int json_kv = 0;
    int code_signals = 0;
    int prose_lines = 0;
    for (const auto & ln : lines) {
        const std::string s = trim_copy(ln);
        if (s.empty()) {
            continue;
        }
        ++non_empty;
        if (s.front() == '"' && s.find("\":") != std::string::npos) {
            ++json_kv;
        }
        const bool has_code_tok =
            starts_with(s, "def ") || starts_with(s, "async def ") || starts_with(s, "class ") ||
            starts_with(s, "struct ") || starts_with(s, "func ") || starts_with(s, "function ") ||
            starts_with(s, "export ") || starts_with(s, "interface ") || starts_with(s, "#include") ||
            starts_with(s, "import ") || starts_with(s, "from ") || starts_with(s, "package ") ||
            starts_with(s, "return ") || s.find("->") != std::string::npos || s.find(":=") != std::string::npos ||
            s.find("self.") != std::string::npos || s.find("this.") != std::string::npos ||
            s.find('(') != std::string::npos || s.find(';') != std::string::npos || s.find('=') != std::string::npos;
        if (has_code_tok) {
            ++code_signals;
        } else if (s != "{" && s != "}" && s != "}," && s != "[" && s != "]" && !starts_with(s, "//") &&
                   !starts_with(s, "#")) {
            // Multiple words separated by spaces without code punctuation
            int spaces = 0;
            for (char c : s) {
                if (c == ' ') {
                    ++spaces;
                }
            }
            if (spaces >= 4) {
                ++prose_lines;
            }
        }
    }
    if (non_empty < 3) {
        return true;
    }
    if (json_kv * 2 >= non_empty && lang == symbolic_lang::unknown) {
        return true;
    }
    if (prose_lines * 2 > non_empty && code_signals * 2 < non_empty) {
        return true;
    }
    if (code_signals < 2) {
        return true;
    }
    return false;
}

bool build_source_block(const std::string & code_text, symbolic_lang hint, symbolic_source_block & blk) {
    blk = symbolic_source_block();
    blk.lines = split_lines_strip_cr(code_text);
    // Drop trailing empty lines
    while (!blk.lines.empty() && trim_copy(blk.lines.back()).empty()) {
        blk.lines.pop_back();
    }
    if (blk.lines.size() < 3) {
        return false;
    }
    blk.lang = (hint != symbolic_lang::unknown) ? hint : detect_language(blk.lines);
    if (is_json_or_prose_block(blk.lines, blk.lang)) {
        return false;
    }
    if (blk.lang == symbolic_lang::unknown) {
        // Default to cpp-like syntax only if there are clear brace/semicolon/paren code signals
        return false;
    }

    // Parse function headers
    std::vector<std::pair<size_t, symbolic_func_header>> hdrs;
    for (size_t i = 0; i < blk.lines.size(); ++i) {
        symbolic_func_header h;
        if (parse_func_header(blk.lines[i], blk.lang, h)) {
            blk.declared_funcs.insert(h.name);
            blk.func_headers[i] = h;
            hdrs.emplace_back(i, std::move(h));
        }
    }
    for (size_t k = 0; k < hdrs.size(); ++k) {
        symbolic_source_block::func_range fr;
        fr.start_line = hdrs[k].first;
        fr.end_line = (k + 1 < hdrs.size()) ? hdrs[k + 1].first : blk.lines.size();
        fr.hdr = hdrs[k].second;
        blk.func_blocks.push_back(std::move(fr));
    }

    // Count identifiers and extract declared struct/class/interface fields
    bool in_type_block = false;
    int brace_depth = 0;
    bool in_py_class = false;
    size_t py_class_indent = 0;

    for (const auto & ln : blk.lines) {
        const auto toks = lex_non_ws(ln, blk.lang);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            if (toks[ti].kind == tok_kind::ident) {
                ++blk.ident_counts[toks[ti].text];
            }
            // Python `self.<attr>` or TS `this.<attr>` or C++ `this-><attr>`
            if (ti + 2 < toks.size() && toks[ti].kind == tok_kind::ident &&
                (toks[ti].text == "self" || toks[ti].text == "this") &&
                (toks[ti + 1].text == "." || toks[ti + 1].text == "->") &&
                toks[ti + 2].kind == tok_kind::ident && !is_keyword(blk.lang, toks[ti + 2].text)) {
                // Only treat as field if not immediately followed by '(' (a method call is in declared_funcs anyway)
                if (ti + 3 >= toks.size() || toks[ti + 3].text != "(") {
                    blk.declared_fields.insert(toks[ti + 2].text);
                }
            }
        }

        const std::string s = trim_copy(ln);
        if (s.empty()) {
            continue;
        }
        if (blk.lang == symbolic_lang::python) {
            const size_t indent = ln.find_first_not_of(" \t");
            if (starts_with(s, "class ")) {
                in_py_class = true;
                py_class_indent = (indent == std::string::npos) ? 0 : indent;
                continue;
            }
            if (in_py_class) {
                if (indent != std::string::npos && indent <= py_class_indent) {
                    in_py_class = false;
                } else if (!starts_with(s, "def ") && !starts_with(s, "async def ") && !starts_with(s, "@") &&
                           !starts_with(s, "#") && toks.size() >= 2 && toks[0].kind == tok_kind::ident &&
                           (toks[1].text == ":" || toks[1].text == "=") && !is_keyword(blk.lang, toks[0].text)) {
                    blk.declared_fields.insert(toks[0].text);
                }
            }
        } else {
            const bool starts_type =
                starts_with(s, "struct ") || starts_with(s, "class ") || starts_with(s, "interface ") ||
                starts_with(s, "export class ") || starts_with(s, "export interface ") ||
                (starts_with(s, "type ") && s.find(" struct") != std::string::npos);
            if (starts_type && s.find('{') != std::string::npos) {
                in_type_block = true;
                brace_depth = 0;
                for (char c : s) {
                    if (c == '{') {
                        ++brace_depth;
                    } else if (c == '}') {
                        --brace_depth;
                    }
                }
                continue;
            }
            if (in_type_block) {
                if (brace_depth == 1 && s.find('(') == std::string::npos && !starts_with(s, "public:") &&
                    !starts_with(s, "private:") && !starts_with(s, "protected:") && !starts_with(s, "//") &&
                    !starts_with(s, "}")) {
                    if (blk.lang == symbolic_lang::cpp && ends_with(s, ";")) {
                        // Last identifier before '=' or ';'
                        std::string field;
                        for (const auto & tk : toks) {
                            if (tk.text == "=" || tk.text == ";") {
                                break;
                            }
                            if (tk.kind == tok_kind::ident) {
                                field = tk.text;
                            }
                        }
                        if (!field.empty() && !is_keyword(blk.lang, field)) {
                            blk.declared_fields.insert(field);
                        }
                    } else if (blk.lang == symbolic_lang::typescript) {
                        size_t idx = 0;
                        while (idx < toks.size() && toks[idx].kind == tok_kind::ident &&
                               (toks[idx].text == "public" || toks[idx].text == "private" ||
                                toks[idx].text == "protected" || toks[idx].text == "readonly")) {
                            ++idx;
                        }
                        if (idx + 1 < toks.size() && toks[idx].kind == tok_kind::ident &&
                            (toks[idx + 1].text == ":" || toks[idx + 1].text == "?" || toks[idx + 1].text == "=") &&
                            !is_keyword(blk.lang, toks[idx].text)) {
                            blk.declared_fields.insert(toks[idx].text);
                        }
                    } else if (blk.lang == symbolic_lang::go) {
                        if (toks.size() >= 2 && toks[0].kind == tok_kind::ident &&
                            !is_keyword(blk.lang, toks[0].text)) {
                            blk.declared_fields.insert(toks[0].text);
                        }
                    }
                }
                for (char c : s) {
                    if (c == '{') {
                        ++brace_depth;
                    } else if (c == '}') {
                        --brace_depth;
                    }
                }
                if (brace_depth <= 0) {
                    in_type_block = false;
                }
            }
        }
    }
    return true;
}

bool has_control_flow_change(const std::string & orig, const std::string & edit, symbolic_lang lang) {
    std::vector<std::string> o_cf, e_cf;
    for (const auto & tk : lex_non_ws(orig, lang)) {
        if (tk.kind == tok_kind::ident && is_control_flow_kw(tk.text)) {
            o_cf.push_back(tk.text);
        }
    }
    for (const auto & tk : lex_non_ws(edit, lang)) {
        if (tk.kind == tok_kind::ident && is_control_flow_kw(tk.text)) {
            e_cf.push_back(tk.text);
        }
    }
    return o_cf != e_cf;
}

bool is_trivial_import_removal(const std::string & line, symbolic_lang lang) {
    const std::string s = trim_copy(line);
    if (s.empty()) {
        return true;
    }
    if (lang == symbolic_lang::python && (starts_with(s, "from ") || starts_with(s, "import "))) {
        return true;
    }
    if ((lang == symbolic_lang::cpp || lang == symbolic_lang::go || lang == symbolic_lang::typescript) &&
        (starts_with(s, "#include") || starts_with(s, "import "))) {
        return true;
    }
    return false;
}

struct single_rename_match {
    bool ok = false;
    std::string old_id;
    std::string new_id;
    bool all_member_access = false;
};

single_rename_match infer_single_line_rename(const std::string & orig, const std::string & edit, symbolic_lang lang) {
    single_rename_match res;
    const auto t_orig = lex_non_ws(orig, lang);
    const auto t_edit = lex_non_ws(edit, lang);
    // Anti-FP: require at least 3 non-ws tokens (2 for Go struct field declarations like `MaxRetries int`)
    // and reject comment-only or JSON key-value lines
    const size_t min_toks = (lang == symbolic_lang::go) ? 2 : 3;
    if (t_orig.size() != t_edit.size() || t_orig.size() < min_toks) {
        return res;
    }
    if (t_orig[0].kind == tok_kind::comment || t_edit[0].kind == tok_kind::comment) {
        return res;
    }
    if (t_orig[0].kind == tok_kind::str && t_orig.size() >= 2 && t_orig[1].text == ":") {
        return res;
    }

    std::string old_id, new_id;
    bool seen_diff = false;
    bool all_member = true;
    for (size_t i = 0; i < t_orig.size(); ++i) {
        if (t_orig[i].kind == t_edit[i].kind && t_orig[i].text == t_edit[i].text) {
            continue;
        }
        if (t_orig[i].kind != tok_kind::ident || t_edit[i].kind != tok_kind::ident) {
            return res;
        }
        if (!seen_diff) {
            old_id = t_orig[i].text;
            new_id = t_edit[i].text;
            seen_diff = true;
        } else if (t_orig[i].text != old_id || t_edit[i].text != new_id) {
            return res;
        }
        const bool is_mem = (i > 0 && t_orig[i - 1].kind == tok_kind::op &&
                             (t_orig[i - 1].text == "." || t_orig[i - 1].text == "->"));
        if (!is_mem) {
            all_member = false;
        }
    }
    if (!seen_diff || old_id == new_id) {
        return res;
    }
    if (is_keyword(lang, old_id) || is_keyword(lang, new_id)) {
        return res;
    }
    // Verify EVERY occurrence of old_id on orig became new_id on edit (or member-only if all_member)
    for (size_t i = 0; i < t_orig.size(); ++i) {
        if (t_orig[i].kind == tok_kind::ident && t_orig[i].text == old_id) {
            const bool is_mem = (i > 0 && t_orig[i - 1].kind == tok_kind::op &&
                                 (t_orig[i - 1].text == "." || t_orig[i - 1].text == "->"));
            if (!all_member || is_mem) {
                if (t_edit[i].text != new_id) {
                    return res;
                }
            }
        }
    }
    res.ok = true;
    res.old_id = std::move(old_id);
    res.new_id = std::move(new_id);
    res.all_member_access = all_member;
    return res;
}

int32_t count_ident_in_lines(const std::vector<std::string> & lines,
                             size_t from_idx,
                             const std::string & ident,
                             symbolic_lang lang,
                             bool member_only) {
    int32_t count = 0;
    for (size_t i = from_idx; i < lines.size(); ++i) {
        const auto toks = lex_non_ws(lines[i], lang);
        for (size_t j = 0; j < toks.size(); ++j) {
            if (toks[j].kind == tok_kind::ident && toks[j].text == ident) {
                if (!member_only ||
                    (j > 0 && toks[j - 1].kind == tok_kind::op && (toks[j - 1].text == "." || toks[j - 1].text == "->"))) {
                    ++count;
                }
            }
        }
    }
    return count;
}

bool line_contains_ident(const std::string & line, const std::string & ident, symbolic_lang lang) {
    for (const auto & tk : lex_non_ws(line, lang)) {
        if (tk.kind == tok_kind::ident && tk.text == ident) {
            return true;
        }
    }
    return false;
}

std::string join_args(const std::vector<std::string> & args) {
    std::string out;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += args[i];
    }
    return out;
}

std::string apply_reorders_to_line(const std::string & line,
                                   const std::unordered_map<std::string, std::vector<int32_t>> & rules,
                                   symbolic_lang lang) {
    std::string out = line;
    for (const auto & kv : rules) {
        const std::string & fn_name = kv.first;
        const std::vector<int32_t> & perm = kv.second;
        const auto calls = find_calls_in_line(out, fn_name, lang);
        for (size_t ci = calls.size(); ci > 0; --ci) {
            const auto & cs = calls[ci - 1];
            if (cs.args.size() == perm.size()) {
                std::vector<std::string> new_args;
                new_args.reserve(perm.size());
                bool ok = true;
                for (int32_t p : perm) {
                    if (p < 0 || static_cast<size_t>(p) >= cs.args.size()) {
                        ok = false;
                        break;
                    }
                    new_args.push_back(cs.args[static_cast<size_t>(p)]);
                }
                if (ok) {
                    out = out.substr(0, cs.open_idx + 1) + join_args(new_args) + out.substr(cs.close_idx);
                }
            }
        }
    }
    return out;
}

std::unordered_set<std::string> compute_wrapper_closure(const symbolic_source_block & blk,
                                                        const std::unordered_set<std::string> & seeds) {
    std::unordered_set<std::string> wrappers = seeds;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const auto & fb : blk.func_blocks) {
            if (wrappers.find(fb.hdr.name) != wrappers.end()) {
                continue;
            }
            bool calls_target = false;
            for (size_t li = fb.start_line + 1; li < fb.end_line && !calls_target; ++li) {
                for (const auto & tgt : wrappers) {
                    if (!find_calls_in_line(blk.lines[li], tgt, blk.lang).empty()) {
                        calls_target = true;
                        break;
                    }
                }
            }
            if (calls_target) {
                wrappers.insert(fb.hdr.name);
                changed = true;
            }
        }
    }
    return wrappers;
}

std::string apply_sig_add_calls_to_line(const std::string & line,
                                        const std::string & fn_name,
                                        int32_t insert_pos,
                                        const std::string & call_arg_expr,
                                        symbolic_lang lang) {
    std::string out = line;
    const auto calls = find_calls_in_line(out, fn_name, lang);
    for (size_t ci = calls.size(); ci > 0; --ci) {
        const auto & cs = calls[ci - 1];
        if ((insert_pos == 0 && !cs.args.empty() && cs.args.front() == call_arg_expr) ||
            (insert_pos == -1 && !cs.args.empty() && cs.args.back() == call_arg_expr)) {
            continue;
        }
        std::vector<std::string> na = cs.args;
        if (insert_pos == 0) {
            na.insert(na.begin(), call_arg_expr);
        } else {
            na.push_back(call_arg_expr);
        }
        out = out.substr(0, cs.open_idx + 1) + join_args(na) + out.substr(cs.close_idx);
    }
    return out;
}

bool is_prose_prefix(const std::string & line) {
    const std::string s = trim_copy(line);
    if (s.empty()) {
        return false;
    }
    // Markdown headings, list items, blockquotes, or natural-language sentences
    if (starts_with(s, "##") || starts_with(s, "# ") || starts_with(s, "- ") || starts_with(s, "* ") ||
        starts_with(s, "> ") || starts_with(s, "1. ")) {
        return true;
    }
    const bool has_code_sig =
        starts_with(s, "def ") || starts_with(s, "async def ") || starts_with(s, "class ") ||
        starts_with(s, "struct ") || starts_with(s, "func ") || starts_with(s, "function ") ||
        starts_with(s, "export ") || starts_with(s, "interface ") || starts_with(s, "#include") ||
        starts_with(s, "import ") || starts_with(s, "from ") || starts_with(s, "package ") ||
        starts_with(s, "type ") || starts_with(s, "return ") || starts_with(s, "//") ||
        starts_with(s, "{") || starts_with(s, "}") ||
        s.find("->") != std::string::npos || s.find(":=") != std::string::npos ||
        s.find('(') != std::string::npos || s.find(';') != std::string::npos || s.find('=') != std::string::npos;
    if (!has_code_sig) {
        int spaces = 0;
        for (char c : s) {
            if (c == ' ') {
                ++spaces;
            }
        }
        if (spaces >= 4) {
            return true;
        }
    }
    return false;
}

size_t utf8_safe_prefix_len(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s.size();
    }
    size_t len = max_bytes;
    while (len > 0 && (static_cast<unsigned char>(s[len]) & 0xC0u) == 0x80u) {
        --len;
    }
    return len > 0 ? len : max_bytes;
}

} // namespace

void symbolic_drafter::set_tokenizer(symbolic_tokenizer tok) {
    tok_ = std::move(tok);
    piece_cache_.clear();
}

void symbolic_drafter::reset() {
    prompt_len_ = 0;
    blocks_.clear();
    reset_turn_state();
}

void symbolic_drafter::reset_turn_state() {
    synced_out_toks_ = 0;
    committed_text_.clear();
    cached_code_start_ = static_cast<size_t>(-1);
    cached_completed_count_ = static_cast<size_t>(-1);
    cached_block_idx_ = -1;
    dead_blocks_.clear();
    cached_state_ = refactor_state();
    consecutive_misses_ = 0;
    recent_prop_[0] = recent_prop_[1] = recent_prop_[2] = 0;
    recent_acc_[0] = recent_acc_[1] = recent_acc_[2] = 0;
    recent_count_ = 0;
    recent_pos_ = 0;
    stats_ = symbolic_stats();
}

std::string symbolic_drafter::decode_token_cached(int32_t id) {
    auto it = piece_cache_.find(id);
    if (it != piece_cache_.end()) {
        return it->second;
    }
    std::string p = tok_.token_to_piece(id);
    if (piece_cache_.size() < 65536) {
        piece_cache_.emplace(id, p);
    }
    return p;
}

std::string symbolic_drafter::decode_slice(const int32_t * ids, size_t n) {
    std::string out;
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        out += decode_token_cached(ids[i]);
    }
    return out;
}

void symbolic_drafter::on_prompt_ready(const std::vector<int32_t> & prompt_tokens) {
    reset();
    prompt_len_ = prompt_tokens.size();
    if (!enabled() || prompt_tokens.empty()) {
        return;
    }
    // Bound decoding work on very large contexts: source code to refactor is in the recent prompt tail.
    constexpr size_t k_max_prompt_decode_toks = 16384;
    const size_t start = prompt_tokens.size() > k_max_prompt_decode_toks
                             ? prompt_tokens.size() - k_max_prompt_decode_toks
                             : 0;
    const std::string prompt_text = decode_slice(prompt_tokens.data() + start, prompt_tokens.size() - start);
    index_prompt_text(prompt_text);
}

void symbolic_drafter::on_prompt_text_ready(const std::string & prompt_text) {
    reset();
    index_prompt_text(prompt_text);
}

void symbolic_drafter::on_truncate(size_t total_tokens) {
    if (total_tokens < prompt_len_) {
        reset();
        return;
    }
    const size_t new_out = total_tokens - prompt_len_;
    if (new_out < synced_out_toks_) {
        // Re-sync cleanly from the ledger on the next propose call (keep stats/disengaged state for the turn).
        synced_out_toks_ = 0;
        committed_text_.clear();
        cached_code_start_ = static_cast<size_t>(-1);
        cached_completed_count_ = static_cast<size_t>(-1);
        cached_block_idx_ = -1;
        dead_blocks_.clear();
        cached_state_ = refactor_state();
    }
}

void symbolic_drafter::index_prompt_text(const std::string & prompt_text) {
    blocks_.clear();
    // Pass 1: fenced code blocks ```[lang]\n ... \n```
    std::vector<symbolic_source_block> found;
    size_t pos = 0;
    while (pos < prompt_text.size()) {
        const size_t open = prompt_text.find("```", pos);
        if (open == std::string::npos) {
            break;
        }
        const bool at_line_start = (open == 0 || prompt_text[open - 1] == '\n');
        if (!at_line_start) {
            pos = open + 3;
            continue;
        }
        const size_t nl = prompt_text.find('\n', open + 3);
        if (nl == std::string::npos) {
            break;
        }
        if (nl - (open + 3) > 32) {
            pos = open + 3;
            continue;
        }
        const std::string hint_str = trim_copy(prompt_text.substr(open + 3, nl - (open + 3)));
        // Handle empty fenced block ```\n``` without size_t underflow
        if (nl + 1 < prompt_text.size() && prompt_text.compare(nl + 1, 3, "```") == 0) {
            const size_t close_nl = prompt_text.find('\n', nl + 4);
            pos = (close_nl == std::string::npos) ? prompt_text.size() : close_nl + 1;
            continue;
        }
        const size_t close = prompt_text.find("\n```", nl + 1);
        if (close == std::string::npos) {
            break;
        }
        const std::string body = prompt_text.substr(nl + 1, close - (nl + 1));
        symbolic_source_block blk;
        if (build_source_block(body, parse_lang_hint(hint_str), blk)) {
            found.push_back(std::move(blk));
        }
        const size_t close_nl = prompt_text.find('\n', close + 4);
        pos = (close_nl == std::string::npos) ? prompt_text.size() : close_nl + 1;
    }

    // Pass 2: fallback for unfenced raw code blocks in the prompt
    if (found.empty()) {
        const auto all_lines = split_lines_strip_cr(prompt_text);
        std::vector<std::string> run;
        auto flush_run = [&]() {
            if (run.size() >= 6) {
                std::string joined;
                for (size_t i = 0; i < run.size(); ++i) {
                    if (i > 0) {
                        joined.push_back('\n');
                    }
                    joined += run[i];
                }
                symbolic_source_block blk;
                if (build_source_block(joined, symbolic_lang::unknown, blk)) {
                    found.push_back(std::move(blk));
                }
            }
            run.clear();
        };
        for (const auto & ln : all_lines) {
            const std::string s = trim_copy(ln);
            const bool code_like =
                s.empty() || starts_with(s, "def ") || starts_with(s, "async def ") || starts_with(s, "class ") ||
                starts_with(s, "struct ") || starts_with(s, "func ") || starts_with(s, "function ") ||
                starts_with(s, "export ") || starts_with(s, "interface ") || starts_with(s, "#include") ||
                starts_with(s, "import ") || starts_with(s, "from ") || starts_with(s, "package ") ||
                starts_with(s, "return ") || starts_with(s, "//") || starts_with(s, "{") || starts_with(s, "}") ||
                (!ln.empty() && (ln[0] == ' ' || ln[0] == '\t') && !run.empty()) ||
                s.find("->") != std::string::npos || s.find(":=") != std::string::npos ||
                s.find(';') != std::string::npos || s.find("self.") != std::string::npos ||
                s.find("this.") != std::string::npos;
            if (code_like) {
                if (!run.empty() || !s.empty()) {
                    run.push_back(ln);
                }
            } else {
                flush_run();
            }
        }
        flush_run();
    }

    // Store most recent blocks first (up to 8 blocks)
    constexpr size_t k_max_blocks = 8;
    for (size_t i = found.size(); i > 0 && blocks_.size() < k_max_blocks; --i) {
        blocks_.push_back(std::move(found[i - 1]));
    }
}

symbolic_drafter::refactor_state symbolic_drafter::infer_state(
    const symbolic_source_block & blk,
    const std::vector<std::string> & completed_lines) const {
    refactor_state st;
    const auto & orig_lines = blk.lines;
    const symbolic_lang lang = blk.lang;
    const size_t n_orig = orig_lines.size();
    const size_t n_emit = completed_lines.size();

    size_t oi = 0;
    size_t ei = 0;

    // Support partial-file rewrites where the model starts emitting partway into a source block
    // (e.g., only the refactored function/class). Only seek past line 0 if line 0 does not match
    // directly, via trivial import skip, or via a single-line rename / signature edit.
    if (n_emit >= 2 && n_orig > 1 && orig_lines[0] != completed_lines[0]) {
        bool matches_head = is_trivial_import_removal(orig_lines[0], lang);
        if (!matches_head && infer_single_line_rename(orig_lines[0], completed_lines[0], lang).ok) {
            matches_head = true;
        }
        if (!matches_head) {
            symbolic_func_header h0, he;
            if (parse_func_header(orig_lines[0], lang, h0) && parse_func_header(completed_lines[0], lang, he) &&
                h0.name == he.name) {
                matches_head = true;
            }
        }
        if (!matches_head) {
            const std::string e0_trim = trim_copy(completed_lines[0]);
            symbolic_func_header he;
            const bool e0_is_hdr = parse_func_header(completed_lines[0], lang, he);
            for (size_t k = 1; k < n_orig; ++k) {
                if (orig_lines[k] == completed_lines[0] && e0_trim.size() >= 8) {
                    oi = k;
                    break;
                }
                if (e0_is_hdr) {
                    auto hit = blk.func_headers.find(k);
                    if (hit != blk.func_headers.end()) {
                        if (hit->second.name == he.name ||
                            infer_single_line_rename(orig_lines[k], completed_lines[0], lang).ok) {
                            oi = k;
                            break;
                        }
                    }
                }
            }
        }
    }

    while (ei < n_emit && oi < n_orig) {
        const std::string & o_ln = orig_lines[oi];
        const std::string & e_ln = completed_lines[ei];
        const bool non_empty = !trim_copy(e_ln).empty() || !trim_copy(o_ln).empty();

        if (o_ln == e_ln) {
            if (non_empty) {
                ++st.compared_lines;
                ++st.aligned_lines;
                if (trim_copy(o_ln).size() >= 4) {
                    ++st.exact_anchor_lines;
                }
            }
            ++oi;
            ++ei;
            continue;
        }

        // Lookahead for deleted original lines (e.g. removed unused import or blank line)
        size_t matched_skip = 0;
        const size_t max_skip = std::min<size_t>(5, n_orig - oi);
        for (size_t k = 1; k < max_skip; ++k) {
            if (orig_lines[oi + k] == e_ln) {
                matched_skip = k;
                break;
            }
        }
        if (matched_skip > 0) {
            bool all_trivial = true;
            for (size_t k = 0; k < matched_skip; ++k) {
                if (!is_trivial_import_removal(orig_lines[oi + k], lang)) {
                    all_trivial = false;
                    break;
                }
            }
            if (!all_trivial) {
                st.unexplained_edits += static_cast<int32_t>(matched_skip);
                st.compared_lines += static_cast<int32_t>(matched_skip);
                if (ei + 4 < n_emit) {
                    st.permanent_mismatch = true;
                }
                break;
            }
            if (non_empty) {
                ++st.compared_lines;
                ++st.aligned_lines;
                if (trim_copy(e_ln).size() >= 4) {
                    ++st.exact_anchor_lines;
                }
            }
            oi += matched_skip + 1;
            ++ei;
            continue;
        }

        // Lookahead for inserted emitted lines
        size_t matched_ins = 0;
        const size_t max_ins = std::min<size_t>(4, n_emit - ei);
        for (size_t k = 1; k < max_ins; ++k) {
            if (completed_lines[ei + k] == o_ln) {
                matched_ins = k;
                break;
            }
        }
        if (matched_ins > 0) {
            st.unexplained_edits += static_cast<int32_t>(matched_ins);
            st.compared_lines += static_cast<int32_t>(matched_ins);
            for (size_t k = 0; k < matched_ins; ++k) {
                for (const auto & tk : lex_non_ws(completed_lines[ei + k], lang)) {
                    if (tk.kind == tok_kind::ident && is_control_flow_kw(tk.text)) {
                        ++st.control_flow_edits;
                        break;
                    }
                }
            }
            if (ei + 4 < n_emit) {
                st.permanent_mismatch = true;
            }
            break;
        }

        if (non_empty) {
            ++st.compared_lines;
        }

        // 1-to-1 edited line pair (o_ln, e_ln)
        bool explained = false;

        // 1. Already explained by active rename_map / member_rename_map
        if ((!st.rename_map.empty() || !st.member_rename_map.empty()) &&
            replace_ident_in_line(o_ln, st.rename_map, st.member_rename_map, lang) == e_ln) {
            explained = true;
        }

        // 2. Function header changes: sig_reorder or sig_add (NEVER return-type/error migrations)
        symbolic_func_header o_hdr, e_hdr;
        const bool both_hdr = !explained && parse_func_header(o_ln, lang, o_hdr) &&
                              parse_func_header(e_ln, lang, e_hdr) && o_hdr.name == e_hdr.name;
        if (both_hdr && o_hdr.ret_type == e_hdr.ret_type) {
            // 2a. Parameter reorder
            if (o_hdr.param_names.size() >= 2 && o_hdr.param_names.size() == e_hdr.param_names.size() &&
                o_hdr.param_names != e_hdr.param_names) {
                std::vector<int32_t> perm;
                perm.reserve(e_hdr.param_names.size());
                std::vector<bool> used(o_hdr.param_names.size(), false);
                bool valid_perm = true;
                for (const auto & pn : e_hdr.param_names) {
                    if (pn.empty()) {
                        valid_perm = false;
                        break;
                    }
                    int32_t found_idx = -1;
                    for (size_t j = 0; j < o_hdr.param_names.size(); ++j) {
                        if (!used[j] && o_hdr.param_names[j] == pn) {
                            found_idx = static_cast<int32_t>(j);
                            used[j] = true;
                            break;
                        }
                    }
                    if (found_idx < 0) {
                        valid_perm = false;
                        break;
                    }
                    perm.push_back(found_idx);
                }
                if (valid_perm) {
                    st.reorder_rules[o_hdr.name] = std::move(perm);
                    st.triggered = true;
                    st.rule_kind = symbolic_rule_kind::sig_reorder;
                    ++st.exact_anchor_lines; // Structural header anchor
                    explained = true;
                }
            }
            // 2b. Parameter addition (1 param prepended or appended)
            else if (e_hdr.param_names.size() == o_hdr.param_names.size() + 1) {
                int32_t ins_pos = 1; // invalid sentinel
                std::string new_decl, new_name;
                const size_t old_n = o_hdr.param_names.size();
                bool match_prepend = true;
                for (size_t j = 0; j < old_n; ++j) {
                    if (e_hdr.param_names[j + 1] != o_hdr.param_names[j]) {
                        match_prepend = false;
                        break;
                    }
                }
                bool match_append = true;
                for (size_t j = 0; j < old_n; ++j) {
                    if (e_hdr.param_names[j] != o_hdr.param_names[j]) {
                        match_append = false;
                        break;
                    }
                }
                if (match_prepend) {
                    ins_pos = 0;
                    new_decl = e_hdr.params_raw.front();
                    new_name = e_hdr.param_names.front();
                } else if (match_append) {
                    ins_pos = -1;
                    new_decl = e_hdr.params_raw.back();
                    new_name = e_hdr.param_names.back();
                }
                if (ins_pos != 1 && !new_name.empty()) {
                    const bool has_default = new_decl.find('=') != std::string::npos;
                    bool propagated = false;
                    for (auto & kv : st.sig_add_rules) {
                        if (kv.second.insert_pos == ins_pos && kv.second.param_name == new_name) {
                            st.propagate_wrappers = true;
                            st.propagate_seed_fn = kv.first;
                            if (!kv.second.has_call_arg) {
                                kv.second.has_call_arg = true;
                                kv.second.call_arg_expr = new_name;
                            }
                            sig_add_rule r;
                            r.insert_pos = ins_pos;
                            r.param_decl = new_decl;
                            r.param_name = new_name;
                            r.has_default = has_default;
                            r.has_call_arg = true;
                            r.call_arg_expr = new_name;
                            st.sig_add_rules[o_hdr.name] = std::move(r);
                            st.triggered = true;
                            st.rule_kind = symbolic_rule_kind::sig_add;
                            propagated = true;
                            break;
                        }
                    }
                    if (!propagated) {
                        sig_add_rule r;
                        r.insert_pos = ins_pos;
                        r.param_decl = new_decl;
                        r.param_name = new_name;
                        r.has_default = has_default;
                        st.sig_add_rules[o_hdr.name] = std::move(r);
                        if (has_default) {
                            // Default-value parameter added: safe to trigger on unchanged call sites
                            // (will only rewrite call sites if a call-site arg insertion is also observed).
                            st.triggered = true;
                            st.rule_kind = symbolic_rule_kind::sig_add;
                        }
                    }
                    ++st.exact_anchor_lines;
                    explained = true;
                }
            }
        }

        // 3. Call-site edit for an observed sig_add rule (reveals exact call_arg_expr)
        if (!explained && !st.sig_add_rules.empty() && !has_control_flow_change(o_ln, e_ln, lang)) {
            for (auto & kv : st.sig_add_rules) {
                const std::string & fn_name = kv.first;
                sig_add_rule & rule = kv.second;
                const auto o_calls = find_calls_in_line(o_ln, fn_name, lang);
                const auto e_calls = find_calls_in_line(e_ln, fn_name, lang);
                if (!o_calls.empty() && o_calls.size() == e_calls.size()) {
                    const auto & o_args = o_calls[0].args;
                    const auto & e_args = e_calls[0].args;
                    if (e_args.size() == o_args.size() + 1) {
                        bool ok_ins = false;
                        std::string inferred_arg;
                        if (rule.insert_pos == 0) {
                            ok_ins = true;
                            for (size_t j = 0; j < o_args.size(); ++j) {
                                if (e_args[j + 1] != o_args[j]) {
                                    ok_ins = false;
                                    break;
                                }
                            }
                            if (ok_ins) {
                                inferred_arg = e_args.front();
                            }
                        } else if (rule.insert_pos == -1) {
                            ok_ins = true;
                            for (size_t j = 0; j < o_args.size(); ++j) {
                                if (e_args[j] != o_args[j]) {
                                    ok_ins = false;
                                    break;
                                }
                            }
                            if (ok_ins) {
                                inferred_arg = e_args.back();
                            }
                        }
                        if (ok_ins && !inferred_arg.empty() &&
                            apply_sig_add_calls_to_line(o_ln, fn_name, rule.insert_pos, inferred_arg, lang) == e_ln) {
                            rule.has_call_arg = true;
                            rule.call_arg_expr = inferred_arg;
                            st.triggered = true;
                            st.rule_kind = symbolic_rule_kind::sig_add;
                            explained = true;
                            break;
                        }
                    }
                }
            }
            // Tolerate body-internal usage of the newly added parameter (without control-flow change)
            if (!explained) {
                for (const auto & kv : st.sig_add_rules) {
                    if (line_contains_ident(e_ln, kv.second.param_name, lang)) {
                        explained = true;
                        break;
                    }
                }
            }
        }

        // 4. Call-site reorder already explained
        if (!explained && !st.reorder_rules.empty()) {
            if (apply_reorders_to_line(o_ln, st.reorder_rules, lang) == e_ln) {
                explained = true;
            }
        }

        // 5. Clean 1-to-1 symbol or field rename
        if (!explained && !has_control_flow_change(o_ln, e_ln, lang)) {
            // Apply any already-known renames first so a second staggered rename on the same line can be seen cleanly
            const std::string o_partial =
                (!st.rename_map.empty() || !st.member_rename_map.empty())
                    ? replace_ident_in_line(o_ln, st.rename_map, st.member_rename_map, lang)
                    : o_ln;
            const auto ren = infer_single_line_rename(o_partial, e_ln, lang);
            if (ren.ok && ren.old_id.size() >= 2) {
                const bool is_decl_field = blk.declared_fields.find(ren.old_id) != blk.declared_fields.end();
                const bool is_decl_func = blk.declared_funcs.find(ren.old_id) != blk.declared_funcs.end();
                if (is_decl_field) {
                    const int32_t rem = count_ident_in_lines(orig_lines, oi + 1, ren.old_id, lang, false);
                    if (rem >= 2) {
                        st.rename_map[ren.old_id] = ren.new_id;
                        st.triggered = true;
                        if (st.rule_kind == symbolic_rule_kind::none) {
                            st.rule_kind = symbolic_rule_kind::field_rename;
                        }
                        explained = true;
                    }
                } else if (ren.all_member_access) {
                    const int32_t rem_mem = count_ident_in_lines(orig_lines, oi + 1, ren.old_id, lang, true);
                    if (rem_mem >= 2) {
                        st.member_rename_map[ren.old_id] = ren.new_id;
                        st.triggered = true;
                        if (st.rule_kind == symbolic_rule_kind::none) {
                            st.rule_kind = symbolic_rule_kind::field_rename;
                        }
                        explained = true;
                    }
                } else if (is_decl_func) {
                    const int32_t rem = count_ident_in_lines(orig_lines, oi + 1, ren.old_id, lang, false);
                    if (rem >= 2) {
                        st.rename_map[ren.old_id] = ren.new_id;
                        st.triggered = true;
                        if (st.rule_kind == symbolic_rule_kind::none) {
                            st.rule_kind = symbolic_rule_kind::symbol_rename;
                        }
                        explained = true;
                    }
                } else {
                    // Local / type / constant identifier rename: require >= 3 remaining uses to stay high-precision
                    const int32_t rem = count_ident_in_lines(orig_lines, oi + 1, ren.old_id, lang, false);
                    if (rem >= 3) {
                        st.rename_map[ren.old_id] = ren.new_id;
                        st.triggered = true;
                        if (st.rule_kind == symbolic_rule_kind::none) {
                            st.rule_kind = symbolic_rule_kind::symbol_rename;
                        }
                        explained = true;
                    }
                }
            }
        }

        if (explained) {
            if (non_empty) {
                ++st.aligned_lines;
            }
        } else {
            ++st.unexplained_edits;
            if (has_control_flow_change(o_ln, e_ln, lang)) {
                ++st.control_flow_edits;
            }
            if (ei + 4 < n_emit) {
                st.permanent_mismatch = true;
            }
            break;
        }

        ++oi;
        ++ei;
    }

    // Strict anti-false-positive gating: zero tolerance for control-flow or unexplained non-mechanical edits
    // (trivial blank/import removals and body-internal sig_add param uses are already handled cleanly above).
    if (st.control_flow_edits >= 1 || st.unexplained_edits >= 1) {
        st.triggered = false;
        st.abstained_reason = "non_mechanical_edits";
    } else if (st.triggered) {
        // Require minimum line-context alignment score before triggering
        const bool min_lines_ok = st.aligned_lines >= 2;
        const bool ratio_ok = st.compared_lines > 0 && (st.aligned_lines * 4 >= st.compared_lines * 3);
        const bool anchor_ok = st.exact_anchor_lines >= 1;
        if (!min_lines_ok || !ratio_ok || !anchor_ok) {
            st.triggered = false;
            st.abstained_reason = "insufficient_alignment";
        }
    }

    if (st.triggered && st.propagate_wrappers && !st.sig_add_rules.empty()) {
        std::unordered_set<std::string> seeds;
        for (const auto & kv : st.sig_add_rules) {
            seeds.insert(kv.first);
        }
        st.wrapper_fns = compute_wrapper_closure(blk, seeds);
    }

    st.orig_cursor = oi;
    return st;
}

std::string symbolic_drafter::project_window(const symbolic_source_block & blk,
                                             const refactor_state & st,
                                             bool include_closing_fence,
                                             size_t max_lines) const {
    if (!st.triggered || st.orig_cursor >= blk.lines.size()) {
        return "";
    }
    const symbolic_lang lang = blk.lang;

    auto sig_rules = st.sig_add_rules;
    const std::unordered_set<std::string> & wrapper_fns = st.wrapper_fns;
    if (st.propagate_wrappers && !sig_rules.empty() && !wrapper_fns.empty()) {
        auto seed_it = !st.propagate_seed_fn.empty() ? sig_rules.find(st.propagate_seed_fn) : sig_rules.end();
        if (seed_it == sig_rules.end()) {
            for (auto it = sig_rules.begin(); it != sig_rules.end(); ++it) {
                if (it->second.has_call_arg) {
                    seed_it = it;
                    break;
                }
            }
        }
        if (seed_it == sig_rules.end()) {
            seed_it = sig_rules.begin();
        }
        const sig_add_rule base_rule = seed_it->second;
        for (const auto & wfn : wrapper_fns) {
            if (sig_rules.find(wfn) == sig_rules.end()) {
                sig_rules[wfn] = base_rule;
            }
        }
    }

    const size_t end_line = std::min(blk.lines.size(), st.orig_cursor + max_lines);
    std::string out;
    out.reserve((end_line - st.orig_cursor) * 64);

    for (size_t idx = st.orig_cursor; idx < end_line; ++idx) {
        std::string ln = blk.lines[idx];

        // Rule 1: symbol / field rename
        if (!st.rename_map.empty() || !st.member_rename_map.empty()) {
            ln = replace_ident_in_line(ln, st.rename_map, st.member_rename_map, lang);
        }

        // Rule 2: parameter reorder
        if (!st.reorder_rules.empty()) {
            ln = apply_reorders_to_line(ln, st.reorder_rules, lang);
        }

        // Rule 3: parameter addition (+ optional wrapper propagation)
        if (!sig_rules.empty()) {
            bool header_rewritten = false;
            symbolic_func_header hdr;
            if (parse_func_header(ln, lang, hdr)) {
                auto rit = sig_rules.find(hdr.name);
                if (rit != sig_rules.end()) {
                    const sig_add_rule & r = rit->second;
                    if (std::find(hdr.param_names.begin(), hdr.param_names.end(), r.param_name) ==
                        hdr.param_names.end()) {
                        std::vector<std::string> np = hdr.params_raw;
                        if (r.insert_pos == 0) {
                            np.insert(np.begin(), r.param_decl);
                        } else {
                            np.push_back(r.param_decl);
                        }
                        ln = hdr.prefix + "(" + join_args(np) + ")" + hdr.suffix;
                    }
                    header_rewritten = true;
                }
            }
            if (!header_rewritten) {
                for (const auto & kv : sig_rules) {
                    const std::string & fn_name = kv.first;
                    const sig_add_rule & r = kv.second;
                    if (!r.has_call_arg) {
                        continue;
                    }
                    ln = apply_sig_add_calls_to_line(ln, fn_name, r.insert_pos, r.call_arg_expr, lang);
                }
            }
        }

        out += ln;
        out.push_back('\n');
    }

    if (include_closing_fence && end_line == blk.lines.size()) {
        out += "```";
    }
    return out;
}

int32_t symbolic_drafter::propose(const std::vector<int32_t> & ledger_tokens, int32_t max_draft, int32_t * out) {
    if (ledger_tokens.size() <= prompt_len_) {
        return 0;
    }
    const size_t n_out = ledger_tokens.size() - prompt_len_;
    return propose_impl(ledger_tokens.data() + prompt_len_, n_out, max_draft, out);
}

int32_t symbolic_drafter::propose_from_output(const std::vector<int32_t> & committed_output,
                                              int32_t max_draft,
                                              int32_t * out) {
    return propose_impl(committed_output.data(), committed_output.size(), max_draft, out);
}

int32_t symbolic_drafter::propose_impl(const int32_t * out_toks, size_t n_out_toks, int32_t max_draft, int32_t * out) {
    if (!enabled() || stats_.disengaged || blocks_.empty() || out_toks == nullptr || out == nullptr ||
        n_out_toks == 0 || max_draft < 1) {
        return 0;
    }

    // Incrementally sync committed output text
    if (n_out_toks < synced_out_toks_) {
        synced_out_toks_ = 0;
        committed_text_.clear();
        cached_code_start_ = static_cast<size_t>(-1);
        cached_completed_count_ = static_cast<size_t>(-1);
        cached_block_idx_ = -1;
        dead_blocks_.clear();
    }
    for (size_t i = synced_out_toks_; i < n_out_toks; ++i) {
        committed_text_ += decode_token_cached(out_toks[i]);
    }
    synced_out_toks_ = n_out_toks;

    // Locate the active code region in committed_text_.
    // If fenced (```lang\n...), skip any preceding <think>...</think> or intro prose and find the active open fence.
    bool has_fence = false;
    size_t code_start = 0;
    {
        size_t fence_count = 0;
        size_t last_open_after_nl = std::string::npos;
        size_t pos = 0;
        while (pos < committed_text_.size()) {
            const size_t f = committed_text_.find("```", pos);
            if (f == std::string::npos) {
                break;
            }
            const bool at_line_start = (f == 0 || committed_text_[f - 1] == '\n');
            if (!at_line_start) {
                pos = f + 3;
                continue;
            }
            ++fence_count;
            const size_t nl = committed_text_.find('\n', f + 3);
            if (fence_count % 2 == 1) {
                if (nl == std::string::npos) {
                    // Opening fence header not finished yet
                    return 0;
                }
                last_open_after_nl = nl + 1;
            } else {
                // Closing fence reached
                last_open_after_nl = std::string::npos;
            }
            pos = (nl == std::string::npos) ? committed_text_.size() : nl + 1;
        }
        if (fence_count > 0) {
            if (last_open_after_nl == std::string::npos) {
                // Most recent code block is already closed!
                return 0;
            }
            has_fence = true;
            code_start = last_open_after_nl;
        }
    }

    // Must have at least one completed line inside the code region
    const size_t last_nl = committed_text_.rfind('\n');
    if (last_nl == std::string::npos || last_nl < code_start) {
        return 0;
    }

    // Unfenced output guard: never trigger if output begins with markdown/prose lines
    if (!has_fence) {
        const size_t first_nl = committed_text_.find('\n');
        const std::string first_line = committed_text_.substr(0, first_nl);
        if (is_prose_prefix(first_line)) {
            return 0;
        }
    }

    const std::string completed_block = committed_text_.substr(code_start, last_nl - code_start);
    const std::string partial_line = committed_text_.substr(last_nl + 1);
    const auto completed_lines = split_completed_lines_strip_cr(completed_block);
    if (completed_lines.size() < 2) {
        return 0;
    }

    // Recompute alignment only when a new completed line arrives (or code_start changes)
    if (cached_code_start_ != code_start || cached_completed_count_ != completed_lines.size()) {
        if (cached_code_start_ != code_start || dead_blocks_.size() != blocks_.size()) {
            dead_blocks_.assign(blocks_.size(), 0);
        }
        cached_code_start_ = code_start;
        cached_completed_count_ = completed_lines.size();
        cached_block_idx_ = -1;
        cached_state_ = refactor_state();

        int32_t best_score = -1;
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            if (dead_blocks_[bi]) {
                continue;
            }
            refactor_state cand = infer_state(blocks_[bi], completed_lines);
            if (cand.permanent_mismatch) {
                dead_blocks_[bi] = 1;
                continue;
            }
            if (cand.triggered) {
                const int32_t score = cand.aligned_lines * 4 + cand.exact_anchor_lines;
                if (score > best_score) {
                    best_score = score;
                    cached_block_idx_ = static_cast<int32_t>(bi);
                    cached_state_ = std::move(cand);
                }
            }
        }
    }

    if (cached_block_idx_ < 0 || !cached_state_.triggered) {
        return 0;
    }

    const symbolic_source_block & blk = blocks_[static_cast<size_t>(cached_block_idx_)];
    const std::string projected = project_window(blk, cached_state_, has_fence, 8);
    if (projected.empty()) {
        return 0;
    }

    // Align with characters already committed on the current partial line
    std::string suffix_text;
    if (!partial_line.empty()) {
        if (projected.size() < partial_line.size() ||
            projected.compare(0, partial_line.size(), partial_line) != 0) {
            return 0;
        }
        suffix_text = projected.substr(partial_line.size());
    } else {
        suffix_text = projected;
    }
    if (suffix_text.empty()) {
        return 0;
    }

    // Cap suffix length so tokenization is fast (160 bytes is plenty for W <= 7 tokens)
    const size_t cap_len = utf8_safe_prefix_len(suffix_text, 160);
    suffix_text.resize(cap_len);

    // Exact BPE boundary alignment using committed tail anchor
    std::vector<int32_t> proposal;
    const size_t anchor_lens[4] = {16, 4, 2, 1};
    bool aligned = false;
    size_t prev_k = 0;
    for (size_t want_k : anchor_lens) {
        const size_t k = std::min(n_out_toks, want_k);
        if (k == 0 || k == prev_k) {
            continue;
        }
        prev_k = k;
        const int32_t * tail_ptr = out_toks + (n_out_toks - k);
        const std::string tail_text = decode_slice(tail_ptr, k);
        std::vector<int32_t> combined = tok_.encode(tail_text + suffix_text);
        if (combined.size() > k && std::equal(tail_ptr, tail_ptr + k, combined.begin())) {
            const size_t take = std::min<size_t>(static_cast<size_t>(max_draft), combined.size() - k);
            proposal.assign(combined.begin() + static_cast<std::ptrdiff_t>(k),
                            combined.begin() + static_cast<std::ptrdiff_t>(k + take));
            aligned = true;
            break;
        }
    }
    if (!aligned) {
        ++stats_.bpe_fallbacks;
        std::vector<int32_t> direct = tok_.encode(suffix_text);
        const size_t take = std::min<size_t>(static_cast<size_t>(max_draft), direct.size());
        proposal.assign(direct.begin(), direct.begin() + static_cast<std::ptrdiff_t>(take));
    }

    if (proposal.empty()) {
        return 0;
    }

    // Reject negative / invalid token IDs
    for (int32_t tid : proposal) {
        if (tid < 0) {
            return 0;
        }
    }

    stats_.rule_kind = symbolic_rule_name(cached_state_.rule_kind);
    const int32_t n_prop = static_cast<int32_t>(proposal.size());
    std::copy(proposal.begin(), proposal.end(), out);
    return n_prop;
}

void symbolic_drafter::observe_round(int32_t proposed, int32_t accepted) {
    if (proposed <= 0) {
        return;
    }
    ++stats_.rounds;
    stats_.proposals += proposed;
    stats_.accepted += accepted;

    if (accepted <= 0) {
        ++consecutive_misses_;
    } else {
        consecutive_misses_ = 0;
    }

    recent_prop_[recent_pos_] = proposed;
    recent_acc_[recent_pos_] = accepted;
    recent_pos_ = (recent_pos_ + 1) % 3;
    if (recent_count_ < 3) {
        ++recent_count_;
    }

    if (!stats_.disengaged) {
        if (consecutive_misses_ >= 2) {
            disengage("2 consecutive misses");
        } else if (recent_count_ >= 3) {
            const int32_t sum_p = recent_prop_[0] + recent_prop_[1] + recent_prop_[2];
            const int32_t sum_a = recent_acc_[0] + recent_acc_[1] + recent_acc_[2];
            if (sum_p > 0 && sum_a * 4 < sum_p) {
                disengage("rolling acceptance < 25% over 3 rounds");
            }
        }
    }
}

void symbolic_drafter::disengage(const std::string & reason) {
    if (!stats_.disengaged) {
        stats_.disengaged = true;
        stats_.disengage_reason = reason;
        ++stats_.disengagements;
    }
}

} // namespace fn::runtime
