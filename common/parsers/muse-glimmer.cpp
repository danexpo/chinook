#include "parsers.h"

// Muse Glimmer 1.5 chat, reasoning, and ATEM tool-call parser.
//
// An assistant turn is rendered as one or more messages, each:
//   "<|start|>assistant to=<recipient><|message|>{content}{END}"
// where END is <|eom|> (more messages follow) or <|eot|> (end of turn):
//   - chain-of-thought: to=self, terminated by <|eom|>
//   - commentary:       to=commentary, terminated by <|eom|> (optional text before tool calls)
//   - final answer:     to=user, terminated by <|eot|>
//   - tool call:        to=<tool_name>, body <atem:function_calls>...</atem:function_calls>
//
// The default generation prompt is "<|start|>assistant"; the model emits its own " to=...<|message|>".
// When thinking is explicitly disabled (enable_thinking == false or reasoning_effort == "none"/"off"),
// we force reasoning_effort="low" in template context (Muse's template only accepts low/medium/high/xhigh)
// and prefill " to=user<|message|>" so the model skips to=self reasoning cleanly.
common_chat_params common_chat_params_init_muse_glimmer(const common_chat_template &          tmpl,
                                                        const autoparser::generation_params & inputs) {
    common_chat_params data;

    // Muse's Jinja template only accepts reasoning_effort in {low, medium, high, xhigh}.
    // If thinking is disabled via enable_thinking=false OR reasoning_effort="none"/"off" in
    // chat_template_kwargs/extra_context, normalize template reasoning_effort to "low" and
    // prefill " to=user<|message|>" so to=self reasoning is skipped cleanly.
    bool disable_thinking = !inputs.enable_thinking;
    autoparser::generation_params eff = inputs;
    if (eff.extra_context.is_object() && eff.extra_context.contains("reasoning_effort") &&
        eff.extra_context["reasoning_effort"].is_string()) {
        const std::string re = eff.extra_context["reasoning_effort"].get<std::string>();
        if (re == "none" || re == "off" || re == "disabled") {
            disable_thinking = true;
            eff.extra_context["reasoning_effort"] = "low";
        }
    }
    if (disable_thinking) {
        if (!eff.extra_context.is_object()) {
            eff.extra_context = json::object();
        }
        eff.extra_context["reasoning_effort"] = "low";
    }

    data.prompt             = common_chat_template_direct_apply_impl(tmpl, eff, std::nullopt, std::nullopt, std::nullopt);
    data.generation_prompt  = "<|start|>assistant";
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking  = true;
    data.thinking_start_tag = "=self<|message|>";
    data.thinking_end_tags  = { "<|eom|>" };

    data.preserved_tokens = {
        "<|start|>", "<|message|>", "<|eom|>",
        // ATEM tool-call markup emitted on " to=<tool>" turns
        "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>",
        "</atem:invoke>", "</atem:function_calls>",
    };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>system"    },
        { COMMON_CHAT_ROLE_TOOL,      "<|start|>tool"      },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|start|>assistant to=self<|message|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<|eom|><|start|>assistant to=user<|message|>" + msg.render_content();
        }
        data.prompt.append(data.generation_prompt);
    } else if (disable_thinking && inputs.add_generation_prompt) {
        const std::string direct_user = " to=user<|message|>";
        data.generation_prompt += direct_user;
        data.prompt.append(direct_user);
    }

    const bool extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    const bool has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    const bool has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    const bool include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start_token = p.literal("<|start|>");
        auto message     = p.literal("<|message|>");
        auto eom         = p.literal("<|eom|>");
        auto start       = p.rule("start", start_token + p.literal("assistant"));

        if (!extract_reasoning && !include_grammar) {
            auto any_hdr = p.optional(p.literal(" to=user") | p.literal(" to=commentary") | p.literal(" to=self")) + message;
            return start + p.optional(any_hdr) + p.content(p.rest());
        }

        if (extract_reasoning) {
            p.rule("analysis", p.literal(" to=self") + message + p.reasoning(p.until("<|eom|>")) + (eom | p.end()));
        } else {
            p.rule("analysis", p.literal(" to=self") + message + p.content(p.until("<|eom|>")) + (eom | p.end()));
        }
        auto analysis = p.ref("analysis");

        auto recipient = p.optional(p.literal(" to=user") | p.literal(" to=commentary"));
        auto final_msg = p.rule("final", recipient + message + p.content(p.until("<|eom|>")));

        if (has_response_format) {
            auto response_json   = p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema));
            auto response_format = p.rule("response-format",
                recipient + message +
                ((p.literal("```json") + p.space() + response_json + p.space() + p.literal("```")) | response_json));

            return p.zero_or_more(start + analysis) + start + response_format;
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto arg_close    = p.tool_arg_close(p.literal("</atem:parameter>"));
            auto string_value = p.tool_arg_string_value(p.until("</atem:parameter>")) + arg_close;

            auto tool_choice = p.choice();
            size_t tool_index = 0;
            foreach_function(inputs.tools, [&](const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                std::vector<common_peg_parser> arg_rules;
                size_t param_index = 0;
                foreach_parameter(function, [&](const common_chat_schema_property & prop,
                                                const common_chat_schema_document_ptr & doc) {
                    auto value_parser = p.eps();
                    if (prop.schema->may_be_string()) {
                        value_parser = string_value;
                    } else {
                        value_parser = p.tool_arg_json_value(
                                p.schema(p.json(),
                                         "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema",
                                         doc, *prop.schema)) +
                                       arg_close;
                    }

                    arg_rules.push_back(p.tool_arg(
                        p.tool_arg_open(p.literal("<atem:parameter name=\"") +
                                        p.tool_arg_name(p.literal(prop.name)) +
                                        p.literal("\">")) +
                        value_parser));
                    ++param_index;
                });

                auto args = p.eps();
                if (!arg_rules.empty()) {
                    args = p.zero_or_more(p.choice(arg_rules) + p.space());
                }

                auto open = p.tool_open(start_token + p.literal("assistant to=") + p.tool_name(p.literal(name)) + message);
                auto body = p.rule("tool-" + std::to_string(tool_index),
                    p.literal("<atem:function_calls>") + p.space() +
                    p.literal("<atem:invoke name=\"" + name + "\">") + p.space() +
                    p.tool_args(args) +
                    p.tool_close(p.literal("</atem:invoke>") + p.space() + p.literal("</atem:function_calls>")));

                tool_choice |= p.tool(open + body);
                ++tool_index;
            });

            auto more       = inputs.parallel_tool_calls ? p.zero_or_more(eom + tool_choice) : p.eps();
            auto tool_calls = p.rule("tool-calls", tool_choice + more);

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return p.zero_or_more(start + analysis) + tool_calls;
            }
            auto trailing_calls = p.optional(eom + tool_calls);
            return p.zero_or_more(start + analysis) + (tool_calls | (start + final_msg + trailing_calls));
        }

        return p.zero_or_more(start + analysis) + start + final_msg;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;
        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, false);
        });
    }

    return data;
}
