/* ERNIE-5.5 reasoning, <ernie:tool_call><invoke> parsing, streaming and Jinja template. */
#include "rad_test.h"
#include "chatparse_test_util.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "../arch/ernie55/chat.h"

#include "util/json.h"
#include <string>

using namespace rad;
using json = Json;

static const json& tools() { return rad_chattest::sample_tools(); }

static ChatFormat format() { return rad_chattest::format_from_abi(ernie55::ernie55_chat_format()); }

static std::shared_ptr<const ReplyParser> parser(const std::string& prefix, bool with_tools = true) {
    return rad_chattest::make_parser(format(), prefix, with_tools ? &tools() : nullptr);
}

TEST(ernie55_thinking_and_parallel_invoke_calls_survive_one_byte_streaming) {
    auto p = parser("<|ERNIE_MASK|><|ernie:im_start|>assistant\n<ernie:think>");
    REQUIRE(p != nullptr);
    const std::string s =
        "I should look.</ernie:think>Checking."
        "<ernie:tool_call>\n"
        "<invoke name=\"weather\"><parameter name=\"city\">Paris</parameter>"
        "<parameter name=\"days\">3</parameter>"
        "<parameter name=\"verbose\">true</parameter>"
        "<parameter name=\"units\">[\"C\",\"F\"]</parameter></invoke>\n"
        "<invoke name=\"ping\"></invoke>\n"
        "</ernie:tool_call>";
    const ReplyMessage expected = reply_parse(*p, s);
    CHECK_EQ(expected.reasoning, std::string("I should look."));
    CHECK_EQ(expected.content, std::string("Checking."));
    REQUIRE_EQ(expected.calls.size(), (size_t)2);
    CHECK_EQ(expected.calls[0].name, std::string("weather"));
    CHECK(expected.calls[0].closed);
    const json args = json::parse(expected.calls[0].arguments);
    CHECK_EQ(args["city"].get<std::string>(), std::string("Paris"));
    CHECK_EQ(args["days"].get<int>(), 3);
    CHECK_EQ(args["verbose"].get<bool>(), true);
    CHECK(args["units"] == json::array({"C", "F"}));
    CHECK_EQ(expected.calls[1].name, std::string("ping"));
    CHECK(json::parse(expected.calls[1].arguments) == json::object());
    CHECK(expected.calls[1].closed);

    rad_chattest::check_one_byte_stream(*p, s, expected);
}

TEST(ernie55_thinking_off_and_unclosed_thought_before_tool_call) {
    auto off = parser("<|ernie:im_start|>assistant\n<ernie:think></ernie:think>", false);
    REQUIRE(off != nullptr);
    const ReplyMessage a = reply_parse(*off, "Hello.");
    CHECK(a.reasoning.empty());
    CHECK_EQ(a.content, std::string("Hello."));

    auto on = parser("<|ernie:im_start|>assistant\n<ernie:think>");
    REQUIRE(on != nullptr);
    const ReplyMessage b =
        reply_parse(*on, "Plan.<ernie:tool_call>\n<invoke name=\"ping\"></invoke>\n</ernie:tool_call>");
    CHECK_EQ(b.reasoning, std::string("Plan."));
    REQUIRE_EQ(b.calls.size(), (size_t)1);
    CHECK_EQ(b.calls[0].name, std::string("ping"));
    CHECK(b.calls[0].closed);
}

TEST(ernie55_grammar_starts_on_tool_call_opener) {
    const ChatFormat f = format();
    ChatGrammarRequest req;
    req.tools = &tools();
    req.generation_prompt = "<ernie:think>";
    ChatGrammar g;
    std::string why;
    CHECK_OK(chat_format_grammar(f, req, &g, &why));
    CHECK(g.lazy);
    CHECK(!g.text.empty());
    REQUIRE_EQ(g.trigger_words.size(), (size_t)1);
    CHECK_EQ(g.trigger_words[0], std::string("<ernie:tool_call>"));
}

TEST(ernie55_jinja_template_renders_settings_tools_history_and_generation_prompt) {
    const std::string path = std::string(RAD_CHAT_FIXTURES) + "/../../../deploy/chat-templates/ernie55-chat-template.jinja";
    std::ifstream file(path, std::ios::binary);
    REQUIRE((bool)file);
    std::ostringstream ss;
    ss << file.rdbuf();

    ChatTemplate t;
    REQUIRE_EQ(t.load(ss.str(), "<|begin_of_sentence|>", "<|ernie:im_end|>"), RAD_OK);

    const json messages = json::array({
        {{"role", "system"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "Hello"}}
    });
    for (bool think : {true, false}) {
        ChatOptions opt;
        opt.enable_thinking = think;
        ChatPrompt p;
        REQUIRE_EQ(t.apply(messages, json::array(), opt, &p), RAD_OK);
        CHECK(p.prompt.find("<|ERNIE_MASK|><|ernie:im_start|>system\n<ernie:system_setting>\n"
                            "Be concise.\n</ernie:system_setting>\n<ernie:global_setting>") == 0);
        if (think) {
            CHECK(p.prompt.find("reasoning_effort=high") != std::string::npos);
            CHECK(p.prompt.ends_with("<|ernie:im_start|>assistant\n<ernie:think>"));
        } else {
            CHECK(p.prompt.find("reasoning_effort=") == std::string::npos);
            CHECK(p.prompt.ends_with("<|ernie:im_start|>assistant\n<ernie:think></ernie:think>"));
        }
    }

    ChatOptions low;
    low.template_kwargs["reasoning_effort"] = "\"low\"";
    ChatPrompt lp;
    REQUIRE_EQ(t.apply(messages, tools(), low, &lp), RAD_OK);
    CHECK(lp.prompt.find("reasoning_effort=low") != std::string::npos);
    CHECK(lp.prompt.find("parallel_tool_calls=True") != std::string::npos);
    CHECK(lp.prompt.find("<ernie:tool_list>\n[") != std::string::npos);

    const json history = json::parse(R"([
      {"role":"user","content":"Weather?"},
      {"role":"assistant","content":"","reasoning_content":"Check.","tool_calls":[
        {"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Paris\",\"days\":3}"}}]},
      {"role":"tool","tool_call_id":"call_1","content":"Sunny"},
      {"role":"tool","tool_call_id":"call_2","content":"OK"}
    ])");
    ChatPrompt hp;
    REQUIRE_EQ(t.apply(history, tools(), ChatOptions{}, &hp), RAD_OK);
    CHECK(hp.prompt.find("<ernie:think>Check.</ernie:think><ernie:tool_call>\n"
                         "<invoke name=\"weather\"><parameter name=\"city\">Paris</parameter>"
                         "<parameter name=\"days\">3</parameter></invoke>\n"
                         "</ernie:tool_call><|ernie:im_end|>") != std::string::npos);
    CHECK(hp.prompt.find("<|ernie:im_start|>tool\n"
                         "<ernie:tool_output>Sunny</ernie:tool_output>\n"
                         "<ernie:tool_output>OK</ernie:tool_output><|ernie:im_end|>") != std::string::npos);
}

TEST(ernie55_real_call_quoting_format_tags_in_arg_survives_unclosed_think) {
    auto p = parser("<|ernie:im_start|>assistant\n<ernie:think>");
    REQUIRE(p != nullptr);
    const std::string arg_val = "literal </ernie:tool_call> then </ernie:think> inside arg";
    const std::string reply =
        "Plan."
        "<ernie:tool_call>\n"
        "<invoke name=\"weather\"><parameter name=\"city\">" + arg_val + "</parameter></invoke>\n"
        "</ernie:tool_call>";

    auto check_msg = [&](const ReplyMessage& m) {
        CHECK_EQ(m.reasoning, std::string("Plan."));
        CHECK(m.content.empty());
        REQUIRE_EQ(m.calls.size(), (size_t)1);
        CHECK_EQ(m.calls[0].name, std::string("weather"));
        CHECK(m.calls[0].closed);
        CHECK_EQ(json::parse(m.calls[0].arguments)["city"].get<std::string>(), arg_val);
    };

    check_msg(reply_parse(*p, reply));

    auto stream = p->open();
    for (char c : reply) stream->feed(std::string_view(&c, 1), nullptr);
    stream->finish(nullptr);
    check_msg(stream->message());
}

TEST(ernie55_quoted_call_in_reasoning_with_nested_tags_stays_reasoning) {
    auto p = parser("<|ernie:im_start|>assistant\n<ernie:think>");
    REQUIRE(p != nullptr);
    const std::string quoted =
        "Example: <ernie:tool_call><invoke name=\"weather\"><parameter name=\"city\">"
        "foo </ernie:tool_call> and </ernie:think> bar"
        "</parameter></invoke></ernie:tool_call> done.";
    const std::string reply = quoted + "</ernie:think>Final answer.";

    auto check_msg = [&](const ReplyMessage& m) {
        CHECK_EQ(m.reasoning, quoted);
        CHECK_EQ(m.content, std::string("Final answer."));
        CHECK(m.calls.empty());
    };

    check_msg(reply_parse(*p, reply));

    auto stream = p->open();
    for (char c : reply) stream->feed(std::string_view(&c, 1), nullptr);
    stream->finish(nullptr);
    check_msg(stream->message());
}

TEST(ernie55_quoted_arg_straddling_hold_limit_agrees_whole_and_bytewise) {
    auto p = parser("<|ernie:im_start|>assistant\n<ernie:think>");
    REQUIRE(p != nullptr);
    const std::string pad(33 * 1024, 'x');
    const std::string reply =
        "Plan.<ernie:tool_call><invoke name=\"weather\"><parameter name=\"city\">" +
        pad + "</ernie:tool_call></ernie:think></parameter></invoke></ernie:tool_call>";
    const ReplyMessage whole = reply_parse(*p, reply);
    auto stream = p->open();
    for (char c : reply) stream->feed(std::string_view(&c, 1), nullptr);
    stream->finish(nullptr);
    const ReplyMessage& by_byte = stream->message();
    CHECK_EQ(whole.reasoning, by_byte.reasoning);
    CHECK_EQ(whole.content, by_byte.content);
    REQUIRE_EQ(whole.calls.size(), (size_t)1);
    REQUIRE_EQ(by_byte.calls.size(), (size_t)1);
    CHECK_EQ(whole.calls[0].name, by_byte.calls[0].name);
    CHECK_EQ(whole.calls[0].arguments, by_byte.calls[0].arguments);
}

RAD_TEST_MAIN()
