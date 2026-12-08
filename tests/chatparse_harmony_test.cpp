/* chatparse_harmony_test.cpp -- OpenAI Harmony multi-channel protocol (GPT-OSS 20B / 120B). */
#include "rad_test.h"

#include "rad_builder.h"
#include "sample/gbnf.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "util/json.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace rad;
using json = Json;

namespace {

ChatFormat harmony_format() {
    RadChatFormat c{};
    c.struct_size         = (uint32_t)sizeof(RadChatFormat);
    c.name                = "plugin:gptoss";
    c.reasoning_open      = "<|channel|>analysis<|message|>";
    c.reasoning_close     = "<|end|>";
    c.reasoning_in_prompt = RAD_CHAT_THINK_NEVER;
    c.name_prefix         = "to=functions.";
    c.args_form           = RAD_CHAT_ARGS_HARMONY;

    ChatFormat f;
    std::string why;
    const int st = chat_format_from_abi(&c, &f, &why);
    if (st < 0) std::fprintf(stderr, "chat_format_from_abi failed: %s\n", why.c_str());
    return f;
}

json sample_tools() {
    return json::array({
        json{
            { "type", "function" },
            { "function",
              { { "name", "get_weather" },
                { "description", "Get current weather" },
                { "parameters",
                  { { "type", "object" },
                    { "properties",
                      { { "city", { { "type", "string" } } },
                        { "units", { { "type", "string" } } } } },
                    { "required", json::array({ "city" }) } } } } },
        },
        json{
            { "type", "function" },
            { "function",
              { { "name", "get_time" },
                { "description", "Get current time" },
                { "parameters", { { "type", "object" }, { "properties", json::object() } } } } },
        },
    });
}

std::shared_ptr<const ReplyParser> make_parser(const json* tools = nullptr,
                                               bool extract_reasoning = true,
                                               std::string generation_prompt = "<|start|>assistant") {
    std::shared_ptr<const ReplyFormat> rf;
    std::string why;
    if (ReplyFormat::compile(harmony_format(), &rf, &why) < 0) return nullptr;
    ReplyOptions opt;
    opt.tools             = tools;
    opt.extract_reasoning = extract_reasoning;
    opt.generation_prompt = std::move(generation_prompt);
    std::shared_ptr<const ReplyParser> p;
    if (ReplyParser::create(rf, opt, &p, &why) < 0) return nullptr;
    return p;
}

/* Parse byte-by-byte and verify streaming deltas equal the final message. */
ReplyMessage parse_stream_1b(const ReplyParser& p, std::string_view reply, bool* strict = nullptr) {
    auto s = p.open();
    std::string r, c;
    std::vector<std::pair<std::string, std::string>> calls;
    std::vector<bool> closed;
    std::vector<ReplyEvent> evs;
    for (size_t i = 0; i < reply.size(); ++i) {
        evs.clear();
        s->feed(reply.substr(i, 1), &evs);
        for (const ReplyEvent& e : evs) {
            if (e.kind == ReplyEvent::Reasoning) r += e.text;
            else if (e.kind == ReplyEvent::Content) c += e.text;
            else if (e.kind == ReplyEvent::CallBegin) {
                calls.push_back({ e.text, "" });
                closed.push_back(false);
            } else if (e.kind == ReplyEvent::CallArgs) {
                calls[e.call].second += e.text;
            } else if (e.kind == ReplyEvent::CallEnd) {
                closed[e.call] = true;
            }
        }
    }
    evs.clear();
    s->finish(&evs);
    for (const ReplyEvent& e : evs) {
        if (e.kind == ReplyEvent::Reasoning) r += e.text;
        else if (e.kind == ReplyEvent::Content) c += e.text;
        else if (e.kind == ReplyEvent::CallBegin) {
            calls.push_back({ e.text, "" });
            closed.push_back(false);
        } else if (e.kind == ReplyEvent::CallArgs) {
            calls[e.call].second += e.text;
        } else if (e.kind == ReplyEvent::CallEnd) {
            closed[e.call] = true;
        }
    }
    if (strict) *strict = s->strict();
    const ReplyMessage& m = s->message();
    if (r != m.reasoning || c != m.content || calls.size() != m.calls.size()) {
        std::fprintf(stderr, "stream mismatch: r=%zu/%zu c=%zu/%zu calls=%zu/%zu\n",
                     r.size(), m.reasoning.size(), c.size(), m.content.size(),
                     calls.size(), m.calls.size());
        std::abort();
    }
    for (size_t i = 0; i < calls.size(); ++i) {
        if (calls[i].first != m.calls[i].name || calls[i].second != m.calls[i].arguments ||
            closed[i] != m.calls[i].closed) {
            std::fprintf(stderr, "call %zu stream mismatch\n", i);
            std::abort();
        }
    }
    return m;
}

}  /* namespace */

TEST(harmony_markers_keep_eog_stops) {
    const ChatFormat f = harmony_format();
    std::string why;
    CHECK_OK(chat_format_check(f, &why));
    const std::vector<std::string> markers = chat_format_markers(f);
    auto has = [&](const char* s) {
        return std::find(markers.begin(), markers.end(), s) != markers.end();
    };
    CHECK(has("<|start|>"));
    CHECK(has("<|channel|>"));
    CHECK(has("<|constrain|>"));
    CHECK(has("<|message|>"));
    CHECK(has("<|end|>"));
    /* <|call|> and <|return|> must remain EOG stop tokens. */
    CHECK(!has("<|call|>"));
    CHECK(!has("<|return|>"));
}

TEST(harmony_analysis_and_final) {
    auto p = make_parser();
    CHECK(p != nullptr);
    const std::string reply =
        "<|channel|>analysis<|message|>2 + 2 is 4.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>The answer is 4.";
    bool strict1 = false, strict2 = false;
    const ReplyMessage m1 = reply_parse(*p, reply, &strict1);
    const ReplyMessage m2 = parse_stream_1b(*p, reply, &strict2);
    CHECK(strict1 && strict2);
    CHECK_EQ(m1.reasoning, "2 + 2 is 4.");
    CHECK_EQ(m1.content, "The answer is 4.");
    CHECK(m1.calls.empty());
    CHECK_EQ(m2.reasoning, m1.reasoning);
    CHECK_EQ(m2.content, m1.content);
}

TEST(harmony_no_extract_reasoning) {
    auto p = make_parser(nullptr, /*extract_reasoning=*/false);
    CHECK(p != nullptr);
    const std::string reply =
        "<|channel|>analysis<|message|>Thinking.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Answer.";
    const ReplyMessage m = parse_stream_1b(*p, reply);
    CHECK(m.reasoning.empty());
    CHECK_EQ(m.content, "Thinking.Answer.");
}

TEST(harmony_tool_call_role_header_eof) {
    const json tools = sample_tools();
    auto p = make_parser(&tools);
    CHECK(p != nullptr);
    /* Normal GPT-OSS generation stops at <|call|> EOG, so <|call|> is not in the text. */
    const std::string reply =
        "<|channel|>analysis<|message|>Need weather for Paris.<|end|>"
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|constrain|>json<|message|>{\"city\":\"Paris\",\"units\":\"c\"}";
    bool strict = false;
    const ReplyMessage m = parse_stream_1b(*p, reply, &strict);
    CHECK(strict);
    CHECK_EQ(m.reasoning, "Need weather for Paris.");
    CHECK(m.content.empty());
    CHECK_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "get_weather");
    CHECK_EQ(m.calls[0].arguments, "{\"city\":\"Paris\",\"units\":\"c\"}");
    CHECK(m.calls[0].closed);
}

TEST(harmony_tool_call_channel_header_and_preamble) {
    const json tools = sample_tools();
    auto p = make_parser(&tools);
    CHECK(p != nullptr);
    const std::string reply =
        "<|channel|>commentary<|message|>Let me check.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_weather "
        "<|constrain|>json<|message|>{\"city\":\"Tokyo\"}<|call|>";
    bool strict = false;
    const ReplyMessage m = parse_stream_1b(*p, reply, &strict);
    CHECK(strict);
    CHECK_EQ(m.content, "Let me check.");
    CHECK_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "get_weather");
    CHECK_EQ(m.calls[0].arguments, "{\"city\":\"Tokyo\"}");
    CHECK(m.calls[0].closed);
}

TEST(harmony_stray_commentary_and_zero_arg_call) {
    const json tools = sample_tools();
    auto p = make_parser(&tools);
    CHECK(p != nullptr);
    const std::string reply =
        "<|channel|>commentary to=assistant<|channel|>analysis<|message|>Check time.<|end|>"
        "<|start|>assistant to=functions.get_time<|channel|>commentary<|message|><|call|>";
    const ReplyMessage m = parse_stream_1b(*p, reply);
    CHECK_EQ(m.reasoning, "Check time.");
    CHECK_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "get_time");
    CHECK_EQ(m.calls[0].arguments, "{}");
    CHECK(m.calls[0].closed);
}

TEST(harmony_truncated_tool_call_stays_open) {
    const json tools = sample_tools();
    auto p = make_parser(&tools);
    CHECK(p != nullptr);
    const std::string reply =
        "<|start|>assistant to=functions.get_weather<|channel|>commentary "
        "<|constrain|>json<|message|>{\"city\":\"Par";
    const ReplyMessage m = parse_stream_1b(*p, reply);
    CHECK_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "get_weather");
    CHECK(!m.calls[0].closed);
}

TEST(harmony_continuation_prompt) {
    auto p = make_parser(nullptr, true, "<|start|>assistant<|channel|>analysis<|message|>prefill ");
    CHECK(p != nullptr);
    const std::string reply = "continued.<|end|><|start|>assistant<|channel|>final<|message|>Done.";
    const ReplyMessage m = parse_stream_1b(*p, reply);
    CHECK_EQ(m.reasoning, "continued.");
    CHECK_EQ(m.content, "Done.");
}

TEST(harmony_grammar_rf_and_required_tool) {
    const ChatFormat f = harmony_format();
    const json tools = sample_tools();
    ChatGrammar g;
    std::string why;

    /* Auto tools: unconstrained. */
    ChatGrammarRequest req;
    req.tools = &tools;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(g.text.empty());

    /* Required tool: constrained. */
    req.require_call = true;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(!g.text.empty());
    CHECK(!g.lazy);
    CHECK(g.text.find("to=functions.get_weather") != std::string::npos);

    /* Response format: constrained. */
    ChatGrammarRequest rf_req;
    const json schema = { { "type", "object" },
                          { "properties", { { "ok", { { "type", "boolean" } } } } },
                          { "required", json::array({ "ok" }) } };
    rf_req.json_schema = &schema;
    CHECK_OK(chat_format_grammar(f, rf_req, &g, &why));
    CHECK(!g.text.empty());
    CHECK(g.text.find("<|channel|>final") != std::string::npos);
}

TEST(harmony_whitespace_only_tool_call_streams_cleanly) {
    const json tools = sample_tools();
    auto p = make_parser(&tools);
    REQUIRE(p != nullptr);
    const std::string reply =
        "<|start|>assistant to=functions.get_time<|channel|>commentary<|message|>   \n  <|call|>";

    /* Stream byte-by-byte, checking ReplyStream::held() never underflows and buffers the leading
     * whitespace until closure normalizes the empty call to "{}". */
    auto s = p->open();
    std::string streamed_args;
    std::vector<ReplyEvent> evs;
    size_t max_space = 0;
    for (size_t i = 0; i < reply.size(); ++i) {
        evs.clear();
        s->feed(reply.substr(i, 1), &evs);
        const ReplyHeld h = s->held();
        CHECK(h.delimiter < 1024);
        CHECK(h.space < 1024);
        max_space = std::max(max_space, h.space);
        for (const ReplyEvent& e : evs)
            if (e.kind == ReplyEvent::CallArgs) streamed_args += e.text;
    }
    evs.clear();
    s->finish(&evs);
    for (const ReplyEvent& e : evs)
        if (e.kind == ReplyEvent::CallArgs) streamed_args += e.text;

    CHECK(max_space >= 6);
    CHECK_EQ(streamed_args, "{}");
    const ReplyMessage m = parse_stream_1b(*p, reply);
    REQUIRE_EQ(m.calls.size(), (size_t)1);
    CHECK_EQ(m.calls[0].name, "get_time");
    CHECK_EQ(m.calls[0].arguments, "{}");
    CHECK(m.calls[0].closed);

    /* Non-empty call with leading whitespace flushes leading spaces once payload starts. */
    const std::string with_ws =
        "<|start|>assistant to=functions.get_weather<|channel|>commentary<|message|>  "
        "{\"city\":\"Paris\"}<|call|>";
    const ReplyMessage m2 = parse_stream_1b(*p, with_ws);
    REQUIRE_EQ(m2.calls.size(), (size_t)1);
    CHECK_EQ(m2.calls[0].arguments, "  {\"city\":\"Paris\"}");
    CHECK(m2.calls[0].closed);
}

TEST(harmony_grammar_optional_space_and_unmatched_tool) {
    const ChatFormat f = harmony_format();
    const json tools = sample_tools();
    ChatGrammar g;
    std::string why;

    ChatGrammarRequest req;
    req.tools = &tools;
    req.require_call = true;
    REQUIRE_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(!g.text.empty());

    SimpleVocab vocab;
    for (int ch = 32; ch < 127; ++ch) vocab.add(std::string(1, (char)ch));
    vocab.add("<|call|>", true);

    auto accepts = [&](const std::string& sample) {
        std::unique_ptr<GbnfGrammar> gm;
        std::string err;
        if (GbnfGrammar::create(g.text, "root", &vocab, false, {}, {}, &gm, &err) != RAD_OK)
            return false;
        if (gm->accept_str(sample) != RAD_OK) return false;
        return gm->complete();
    };
    /* Canonical no-space form and spaced variants must all match. */
    CHECK(accepts("<|channel|>commentary to=functions.get_weather<|constrain|>json<|message|>{\"city\":\"Paris\"}"));
    CHECK(accepts("<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}"));
    CHECK(accepts("<|channel|>commentary to=functions.get_weather json<|message|>{\"city\":\"Paris\"}"));
    CHECK(accepts(" to=functions.get_weather<|channel|>commentary<|constrain|>json<|message|>{\"city\":\"Paris\"}"));
    CHECK(!accepts("<|channel|>commentary to=functions.get_weatherjson<|message|>{\"city\":\"Paris\"}"));

    /* Unmatched only_tool or empty tools with require_call must fail cleanly with empty grammar. */
    ChatGrammar bad;
    bad.text = "stale";
    req.only_tool = "does_not_exist";
    CHECK_EQ(chat_format_grammar(f, req, &bad, &why), (int)RAD_E_INVAL);
    CHECK(bad.text.empty());
    CHECK(!why.empty());

    const json empty_tools = json::array();
    req.tools = &empty_tools;
    req.only_tool.clear();
    why.clear();
    CHECK_EQ(chat_format_grammar(f, req, &bad, &why), (int)RAD_E_INVAL);
    CHECK(bad.text.empty());
    CHECK(!why.empty());

    /* Malformed tool definition (non-string name) must return RAD_E_INVAL, not throw. */
    const json malformed_tools = json::array({
        json{ { "type", "function" }, { "function", { { "name", 5 } } } },
    });
    req.tools = &malformed_tools;
    why.clear();
    bad.text = "stale";
    CHECK_EQ(chat_format_grammar(f, req, &bad, &why), (int)RAD_E_INVAL);
    CHECK(bad.text.empty());
    CHECK(!why.empty());

    /* Response-format + require_call is refused, while response-format alone still emits final. */
    const json schema = { { "type", "object" },
                          { "properties", { { "ok", { { "type", "boolean" } } } } },
                          { "required", json::array({ "ok" }) } };
    ChatGrammarRequest rf_req;
    rf_req.tools = &empty_tools;
    rf_req.require_call = true;
    rf_req.json_schema = &schema;
    ChatGrammar rf_g;
    CHECK_EQ(chat_format_grammar(f, rf_req, &rf_g, &why), (int)RAD_E_INVAL);
    CHECK(rf_g.text.empty());

    rf_req.require_call = false;
    CHECK_OK(chat_format_grammar(f, rf_req, &rf_g, &why));
    CHECK(!rf_g.text.empty());
    CHECK(rf_g.text.find("<|channel|>final") != std::string::npos);
}

RAD_TEST_MAIN()
