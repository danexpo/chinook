#include "parsers.h"

#include <algorithm>
#include <cctype>

// Mistral 5 Nano (NemoChonk) chat, reasoning, and tool-call parser.
//
// Template markers:
//   [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
//   [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
//   [MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]
//   [INST]...[/INST]
//   [THINK]...[/THINK]<content>[TOOL_CALLS]<name>[ARGS]<json></s>
//
// Mistral 5 Nano's embedded Jinja template requires reasoning_effort in {"low", "high", "max"}
// and raises an exception on any other value. We normalize common OpenAI/Chinook aliases here
// (medium -> high, xhigh -> max, none/off/minimal -> low + empty [THINK][/THINK] prefill)
// so standard clients and --reasoning-budget work seamlessly.
common_chat_params common_chat_params_init_nemochonk(const common_chat_template &          tmpl,
                                                     const autoparser::generation_params & inputs) {
    common_chat_params data;

    bool disable_thinking = !inputs.enable_thinking;
    autoparser::generation_params eff = inputs;
    if (eff.extra_context.is_object() && eff.extra_context.contains("reasoning_effort")) {
        const auto & rv = eff.extra_context["reasoning_effort"];
        if (rv.is_string()) {
            std::string re = rv.get<std::string>();
            std::transform(re.begin(), re.end(), re.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (re == "none" || re == "off" || re == "disabled" || re == "minimal") {
                disable_thinking = true;
                eff.extra_context["reasoning_effort"] = "low";
            } else if (re == "medium") {
                eff.extra_context["reasoning_effort"] = "high";
            } else if (re == "xhigh") {
                eff.extra_context["reasoning_effort"] = "max";
            } else if (re == "low" || re == "high" || re == "max") {
                eff.extra_context["reasoning_effort"] = re;
            } else {
                eff.extra_context["reasoning_effort"] = "high";
            }
        } else if (!rv.is_null()) {
            eff.extra_context["reasoning_effort"] = "high";
        }
    }
    if (disable_thinking) {
        if (!eff.extra_context.is_object()) {
            eff.extra_context = json::object();
        }
        eff.extra_context["reasoning_effort"] = "low";
    }

    const bool has_tools           = eff.tools.is_array() && !eff.tools.empty();
    const bool tools_active        = has_tools && eff.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    const bool has_response_format = eff.json_schema.is_object() && !eff.json_schema.empty();
    const bool extract_reasoning   = eff.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    if (has_response_format) {
        if (!eff.extra_context.is_object()) {
            eff.extra_context = json::object();
        }
        eff.extra_context["json_schema"] = eff.json_schema;
    }

    data.supports_thinking  = true;
    data.thinking_start_tag = "[THINK]";
    data.thinking_end_tags  = { "[/THINK]", "[TOOL_CALLS]" };
    data.prompt             = common_chat_template_direct_apply_impl(tmpl, eff, std::nullopt, std::nullopt, std::nullopt);
    data.generation_prompt  = common_chat_template_generation_prompt_impl(tmpl, eff, std::nullopt, std::nullopt, std::nullopt);
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens   = {
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    };

    bool synthetic_empty_think = false;
    if (eff.has_continuation()) {
        const auto & msg = eff.continue_msg;
        data.generation_prompt = "[THINK]" + msg.reasoning_content;
        if (eff.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "[/THINK]" + msg.render_content();
        }
        data.prompt.append(data.generation_prompt);
    } else if (disable_thinking && eff.add_generation_prompt) {
        synthetic_empty_think = true;
        data.generation_prompt += "[THINK][/THINK]";
        data.prompt += "[THINK][/THINK]";
    }

    bool include_grammar = true;
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        // Consume synthetic [THINK][/THINK] prefill outside content even when reasoning_format == NONE.
        auto generation_prompt = synthetic_empty_think
            ? p.optional(p.literal("[THINK][/THINK]"))
            : p.eps();

        auto reasoning_end = p.choice({
            p.literal("[/THINK]"),
            p.peek(p.literal("[TOOL_CALLS]")),
            p.end(),
        });
        auto reasoning =
            extract_reasoning
                ? p.optional(
                      "[THINK]" +
                      p.reasoning(p.until_one_of({ "[/THINK]", "[TOOL_CALLS]" })) +
                      reasoning_end)
                : p.eps();

        if (has_response_format) {
            auto schema_json = p.content(p.schema(p.json(), "response-format", eff.json_schema));
            auto fenced      = "```json" << schema_json << "```";
            return generation_prompt + (reasoning << p.choice({ fenced, schema_json }));
        }

        if (tools_active) {
            auto tool_choice = p.choice();
            size_t tool_index = 0;
            foreach_function(eff.tools, [&](const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                const auto   schema   = common_chat_tool_parameters(function);

                tool_choice |= p.rule(
                    "tool-" + std::to_string(tool_index),
                    p.tool(
                        p.tool_open(p.tool_name(p.literal(name)) + "[ARGS]") +
                        p.space() +
                        p.tool_args(p.schema(p.json_object(), "tool-" + std::to_string(tool_index) + "-schema", schema))));
                ++tool_index;
            });

            auto min_calls  = eff.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;
            auto max_calls  = eff.parallel_tool_calls ? -1 : 1;
            auto one_call   = p.space() + "[TOOL_CALLS]" + p.space() + tool_choice;
            auto tool_calls = p.trigger_rule("tool-call", p.repeat(one_call, min_calls, max_calls));

            if (eff.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO) {
                return generation_prompt +
                       (reasoning << p.content(p.until("[TOOL_CALLS]")) << tool_calls << p.optional(p.content(p.rest())));
            }
            return generation_prompt + (reasoning << p.content(p.until("[TOOL_CALLS]")) << tool_calls << p.space());
        }

        include_grammar = false;
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = !has_response_format && tools_active && eff.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO;

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        if (tools_active) {
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "[TOOL_CALLS]" }
            };
        }
    }

    return data;
}
