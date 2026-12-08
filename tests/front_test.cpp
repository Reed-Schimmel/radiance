/* front_test.cpp -- the listener in front of every model (core/server/front.h).
 *
 *   Read     a request's model comes from the query, a form field, or the body's top-level
 *            string, found without parsing the body
 *   Merged   several models' metrics are one exposition, each family declared once
 *   Reads    what the dashboard polls is told apart from requests for work
 *   Jobs     a finished job is answered by its id with no model, until it expires or is deleted
 *
 * Most cases dispatch in process; discovery activity also uses a loopback listener.
 */
#include "server_fakes.h"
#include "cpp-httplib/httplib.h"

#include "server/front.h"

#include <condition_variable>
#include <ctime>
#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

TransportOptions loopback_opts(const char* api_key = nullptr) {
    TransportOptions o;
    o.host = "127.0.0.1";
    o.port = 0;
    if (api_key) o.api_key = api_key;
    return o;
}

struct LoopbackFront {
    Front front;
    std::thread thread;
    explicit LoopbackFront(const TransportOptions& o = loopback_opts()) : front(o, 0) {}
    ~LoopbackFront() { front.stop(); if (thread.joinable()) thread.join(); }
    bool start() {
        thread = std::thread([this] { front.run(); });
        for (int i = 0; i < 200 && !front.port(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return front.port() > 0;
    }
    httplib::Client client(int timeout_s = 10) const {
        httplib::Client c("127.0.0.1", front.port());
        c.set_read_timeout(timeout_s, 0);
        return c;
    }
};

struct DemandLog {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> names;
    void wire(Front& f) {
        f.set_demand([this](const std::string& n) {
            {
                std::lock_guard<std::mutex> lk(mu);
                names.push_back(n);
            }
            cv.notify_all();
        });
    }
    void clear() { std::lock_guard<std::mutex> lk(mu); names.clear(); }
    bool empty() { std::lock_guard<std::mutex> lk(mu); return names.empty(); }
    std::string front_or_empty() {
        std::lock_guard<std::mutex> lk(mu);
        return names.empty() ? std::string() : names.front();
    }
    bool contains(const char* name) {
        std::lock_guard<std::mutex> lk(mu);
        return std::find(names.begin(), names.end(), name) != names.end();
    }
    bool wait_any(int timeout_s = 10) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::seconds(timeout_s), [&] { return !names.empty(); });
    }
};

std::string comp_body(const char* model) {
    return std::string(R"({"model":")") + model + R"(","prompt":"hello","max_tokens":2})";
}

const json* find_card(const json& data, const char* id) {
    for (const json& c : data)
        if (c.value("id", "") == id) return &c;
    return nullptr;
}

}  /* namespace */

TEST(the_top_level_model_string_is_found_without_a_parse) {
    size_t b = 0, e = 0;
    const std::string body =
        R"({"messages":[{"role":"user","content":"say \"model\": no"}],"n":2,"x":{"model":"inner"},)"
        R"( "model" : "qwen:sql", "stream": true})";
    CHECK(json_top_string(body, "model", &b, &e));
    CHECK_EQ(body.substr(b, e - b), "qwen:sql");
    CHECK(!json_top_string(R"({"messages":[]})", "model", &b, &e));
    CHECK(!json_top_string(R"({"model": 3})", "model", &b, &e));
    CHECK(!json_top_string(R"([{"model":"x"}])", "model", &b, &e));
    CHECK(!json_top_string(R"({"model":"unterminated)", "model", &b, &e));
}

TEST(a_request_names_its_model_by_query_form_or_body) {
    HttpRequest q;
    q.body = R"({"model":"a"})";
    CHECK_EQ(Front::requested_model(q), "a");
    q.query["model"] = "b";
    CHECK_EQ(Front::requested_model(q), "b");
    HttpRequest f;
    f.form.push_back(FormPart{ "model", "", "", "whisper" });
    CHECK_EQ(Front::requested_model(f), "whisper");
    HttpRequest esc;
    esc.body = R"({"model":"a\u002db"})";
    CHECK_EQ(Front::requested_model(esc), "a-b");
    CHECK_EQ(Front::requested_model(HttpRequest{}), "");
}

TEST(the_dashboards_reads_do_not_count_as_wanting_a_model) {
    HttpRequest q;
    for (const char* path : { "/stats", "/sessions", "/graph", "/server_info", "/admin/control-vector" }) {
        q.path = path;
        q.method = "GET";
        CHECK(Front::dashboard_read(q));
        /* The router dispatches a doubled or trailing slash to the same route; so must the
         * read's exemption, or the read wakes a model for a slash. */
        q.path = std::string("/") + path;
        CHECK(Front::dashboard_read(q));
        q.path = std::string(path) + "/";
        CHECK(Front::dashboard_read(q));
    }
    q.path = "/admin/control-vector";
    q.method = "POST";
    CHECK(!Front::dashboard_read(q));
    q.path = "/v1/chat/completions";
    CHECK(!Front::dashboard_read(q));
    q.method = "GET";
    q.path = "/v1/videos/abc";
    CHECK(!Front::dashboard_read(q));
}

/* The set that must not wake a model for a caller its handler will refuse: exactly the routes
 * Server::register_routes guards with local_operator keyless, and nothing beside them. */
TEST(guarded_routes_are_the_local_operator_ones) {
    /* guarded_route reads the front's own copied routes, so the decision is made by an
     * instance's matcher -- a Front with no models installed still carries the full route table
     * (its prototype does), which is exactly the set whose handlers guard. */
    Front f(TransportOptions{}, 0);
    HttpRequest q;
    q.method = "GET";    q.path = "/diagnostics";          CHECK(f.guarded_route(q));
    /* The router collapses "//x" and "x/" into "/x" (split_path, http.cpp) -- the guard sees
     * the same path the handler reaches, or a slash buys the wake the guard denies. */
    q.path = "//diagnostics";                              CHECK(f.guarded_route(q));
    q.path = "/diagnostics/";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/reset_prefix_cache";   CHECK(f.guarded_route(q));
    q.path = "/admin/control-vector";                      CHECK(f.guarded_route(q));
    q.method = "GET";    q.path = "/admin/control-vector"; CHECK(f.guarded_route(q));
    q.method = "DELETE"; q.path = "/sessions";             CHECK(f.guarded_route(q));
    /* The :label form is registered and guarded next to it (server.cpp); the front must not
     * wake a model for a stranger's DELETE /sessions/whatever either. */
    q.path = "/sessions/abc";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/load_lora_adapter"; CHECK(f.guarded_route(q));
    q.path = "/v1/unload_lora_adapter";                    CHECK(f.guarded_route(q));
    /* The rest is unguarded: the open dashboard reads stay as they are, and inference keeps
     * waking its model for whoever asks -- that is what a keyless box is for. */
    q.method = "GET";    q.path = "/sessions";             CHECK(!f.guarded_route(q));
    q.path = "/stats";                                     CHECK(!f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/chat/completions";  CHECK(!f.guarded_route(q));
    q.method = "GET";    q.path = "/v1/models";            CHECK(!f.guarded_route(q));
    /* Shapes the :label pattern cannot match are no route at all, so they wake nothing -- but a
     * trailing slash is not such a shape: the router collapses it to the guarded bare route. */
    q.method = "DELETE"; q.path = "/sessions/";            CHECK(f.guarded_route(q));
    q.path = "/sessions/a/b";                              CHECK(!f.guarded_route(q));
}

TEST(slot_changes_do_not_bring_a_model_back_but_an_upload_does) {
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 20, false);
    int asked = 0;
    f.set_demand([&](const std::string&) { ++asked; });
    const auto send = [&f](const char* method, const std::string& path) {
        HttpRequest q;
        q.method = method;
        q.path = path;
        q.query["model"] = "test-model";
        q.body = R"({"strength":1})";
        q.headers["Content-Type"] = "application/json";
        return f.forward(std::move(q));
    };
    for (const auto& [method, path] : { std::pair<const char*, const char*>
             { "GET", "/admin/control-vectors" },
             { "POST", "/admin/control-vectors/b" },
             { "DELETE", "/admin/control-vectors/b" },
             { "DELETE", "//admin/control-vectors/b/" } }) {
        const HttpResponse r = send(method, path);
        CHECK_EQ(r.status, 409);
        CHECK(r.body.find("model_not_open") != std::string::npos);
    }
    CHECK(send("DELETE", "/admin/control-vectors/b").body.find("an upload does") !=
          std::string::npos);
    CHECK_EQ(asked, 0);
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    CHECK(f.guarded_route(q));
    CHECK(!Front::dashboard_read(q));
    CHECK_EQ(send("POST", "/admin/control-vectors").status, 503);
    CHECK(asked > 0);
}

/* A model that is not open refuses a request before loading for it. Without slots a string
 * `control_vector` is one of those refusals, as it always was; with them the name is the loaded
 * server's to judge. */
TEST(a_slot_name_wakes_only_a_model_configured_with_slots) {
    for (const bool slots : { false, true }) {
        Front f(TransportOptions{}, 0);
        f.add("test-model", {}, 20, false, {}, slots);
        int asked = 0;
        f.set_demand([&](const std::string&) { ++asked; });
        const auto send = [&f](const char* value) {
            HttpRequest q;
            q.method = "POST";
            q.path = "/v1/chat/completions";
            q.body = std::string(R"({"model":"test-model","messages":[],"control_vector":)") +
                     value + "}";
            q.headers["Content-Type"] = "application/json";
            return f.forward(std::move(q)).status;
        };
        CHECK_EQ(send("7"), 400);
        CHECK_EQ(asked, 0);
        CHECK_EQ(send("\"b\""), slots ? 503 : 400);
        CHECK_EQ(asked > 0, slots);
        f.update("test-model", {}, 20, false, !slots);
        CHECK_EQ(send("\"b\""), slots ? 400 : 503);
    }
}

/* An open model's server answers its own slot routes, the model named by the query. */
TEST(slot_routes_reach_the_named_models_server) {
    FakeCvecSlots cv;
    Fixture model(Fixture::Tweak{ [&](ServerOptions&, Deps& d) { cv.wire(d); } });
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 100, false);
    f.attach("test-model", {}, model.srv.get());
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    q.query = { { "model", "test-model" }, { "name", "x" }, { "first", "1" }, { "last", "3" } };
    q.headers["Content-Type"] = "application/octet-stream";
    q.body = "GGUF";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("upload"));
    q = HttpRequest{};
    q.method = "DELETE";
    q.path = "/admin/control-vectors/b";
    q.query["model"] = "test-model";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("remove"));
    CHECK_EQ(cv.name, std::string("b"));
    q.method = "GET";
    q.path = "/admin/control-vectors";
    CHECK(Front::dashboard_read(q));
    {
        const HttpResponse l = f.forward(q);       /* holds its lease while it lives */
        CHECK_EQ(l.status, 200);
        CHECK(l.body.find("\"vectors\"") != std::string::npos);
    }
    CHECK(f.detach("test-model", 1000));
}

TEST(a_finished_job_is_answered_by_its_id_with_no_model) {
    Front f(TransportOptions{}, 0);
    const int64_t later = (int64_t)std::time(nullptr) + 100;
    int asked = 0;
    const Handler answer = [&](const HttpRequest&) { ++asked; return HttpResponse::json_body(200, "{}"); };
    f.keep_job("video_a", later, 8, answer);
    f.keep_job("shape_b", later, 8, answer);
    HttpRequest q;
    q.method = "GET";
    q.path = "/v1/videos/video_a";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/video_a/content";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/status/shape_b";
    CHECK(f.kept_job(q) != nullptr);
    /* Another job, a prefix of the id, and a route that names no job. */
    q.path = "/v1/videos/video_b";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/video_";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/chat/completions";
    CHECK(f.kept_job(q) == nullptr);
    /* A delete is answered once and forgets it. */
    q.method = "DELETE";
    q.path = "/v1/videos/video_a";
    const Handler del = f.kept_job(q);
    CHECK(del != nullptr);
    CHECK_EQ(del(q).status, 200);
    CHECK_EQ(asked, 1);
    q.method = "GET";
    CHECK(f.kept_job(q) == nullptr);
}

TEST(kept_jobs_expire_and_the_oldest_go_past_the_count) {
    Front f(TransportOptions{}, 0);
    const int64_t now = (int64_t)std::time(nullptr);
    const Handler answer = [](const HttpRequest&) { return HttpResponse::json_body(200, "{}"); };
    HttpRequest q;
    q.method = "GET";
    f.keep_job("old", now - 1, 8, answer);
    q.path = "/v1/videos/old";
    CHECK(f.kept_job(q) == nullptr);
    f.keep_job("a", now + 100, 2, answer);
    f.keep_job("b", now + 100, 2, answer);
    f.keep_job("c", now + 100, 2, answer);
    q.path = "/v1/videos/a";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/b";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/c";
    CHECK(f.kept_job(q) != nullptr);
}

TEST(metrics_from_several_models_declare_each_family_once) {
    const std::string a =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"a\"} 3\n"
        "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
        "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\nrad_step_seconds_sum{model_name=\"a\"} 0.05\n";
    const std::string b =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"b\"} 5\n";
    const std::string m = merge_metrics({ a, b });
    CHECK_EQ(m,
             "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
             "rad_requests_total{model_name=\"a\"} 3\nrad_requests_total{model_name=\"b\"} 5\n"
             "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
             "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\n"
             "rad_step_seconds_sum{model_name=\"a\"} 0.05\n");
}


/* Exercise the public routes: both cards and collection reads retain the server while they
 * inspect it, but only a request for work changes its idle clock and use count. */
TEST(model_discovery_does_not_restart_the_idle_clock) {
    Fixture model;
    std::atomic<bool> held_during_description{ false };
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("test-model", {}, 100, false);
    front.attach("test-model", {}, model.srv.get());
    front.set_describe([&front, &held_during_description](const std::string& name) {
        held_during_description.store(front.activity(name).leases == 1);
        return std::string("{}");
    });
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const auto before = front.activity("test-model");
    for (const char* path : { "/v1/models", "/models", "/v1/models/test-model" }) {
        const auto response = client.Get(path);
        CHECK(response != nullptr);
        if (!response) continue;
        CHECK_EQ(response->status, 200);
        const json card = json::parse(response->body, nullptr, false);
        CHECK(card.is_object());
        if (std::string(path) == "/v1/models/test-model")
            CHECK_EQ(card.value("id", ""), "test-model");
        else {
            CHECK(card.contains("data"));
            if (card.contains("data")) {
                CHECK(!card["data"].empty());
                if (!card["data"].empty()) CHECK_EQ(card["data"][0].value("id", ""), "test-model");
            }
        }
        const auto after = front.activity("test-model");
        CHECK_EQ(after.uses, before.uses);
        CHECK_EQ(after.last_used_ns, before.last_used_ns);
        CHECK_EQ(after.leases, 0);
    }
    CHECK(held_during_description.load());
    const auto response = client.Post("/v1/completions", comp_body("test-model"), "application/json");
    CHECK(response != nullptr);
    if (response) CHECK_EQ(response->status, 200);
    const auto after_work = front.activity("test-model");
    CHECK_EQ(after_work.uses, before.uses + 1);
    CHECK(after_work.last_used_ns >= before.last_used_ns);
    CHECK_EQ(after_work.leases, 0);
}

/* A model's configured context is on its card before it loads, so a client sizes a session
 * without waking it; an open engine's own card still says what it serves. */
TEST(a_card_reports_the_configured_context_without_an_engine) {
    Fixture chat(Fixture::Tweak{[](ServerOptions& o, Deps&) {
        o.model_id = "chat";
        o.max_ctx = 32768;
    }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("chat", {}, 100, false, {}, false, 65536);
    front.add("long", {"long-alias"}, 100, false, {}, false, 131072);
    front.add("trained", {}, 100, false);
    front.add("pool", {}, 100, false, {"long", "trained"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    auto listed = [&](const char* id) {
        const auto r = client.Get("/v1/models");
        CHECK(r && r->status == 200);
        if (!r || r->status != 200) return json::object();
        const json data = json::parse(r->body)["data"];
        const json* card = find_card(data, id);
        CHECK(card != nullptr);
        return card ? *card : json::object();
    };
    auto single = [&](const char* id) {
        const auto r = client.Get(std::string("/v1/models/") + id);
        CHECK(r && r->status == 200);
        return r && r->status == 200 ? json::parse(r->body) : json::object();
    };
    for (const char* id : { "long", "long-alias", "pool" }) {
        CHECK_EQ(listed(id).value("max_model_len", 0), 131072);
        CHECK_EQ(single(id).value("max_model_len", 0), 131072);
    }
    CHECK(!listed("trained").contains("max_model_len"));
    CHECK(!single("trained").contains("max_model_len"));
    CHECK_EQ(listed("chat").value("max_model_len", 0), 65536);

    front.set_parked("long", true);
    CHECK_EQ(listed("long").value("state", ""), "parked");
    CHECK_EQ(single("long").value("max_model_len", 0), 131072);
    front.update("long", {"long-alias"}, 100, false, false, 8192);
    CHECK_EQ(listed("long").value("max_model_len", 0), 8192);

    front.attach("chat", {}, chat.srv.get());
    CHECK_EQ(listed("chat").value("max_model_len", 0), 32768);
    CHECK_EQ(single("chat").value("max_model_len", 0), 32768);
    CHECK(demanded.empty());
}

/* A virtual id (§8.5) is not a model: it routes to whichever member answers, refuses reads
 * without waking one, and its card describes the member it routes to. */
TEST(a_virtual_id_routes_to_the_resident_member) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {"assist"}, 300, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);

    /* Cold: a request naming the virtual id asks for the front of the pool and waits on it;
     * the timeout names both the id and the member. */
    auto r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    if (r) CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
    CHECK(!demanded.empty());
    if (!demanded.empty()) CHECK_EQ(demanded.front_or_empty(), "flashnext");
    demanded.clear();   /* what comes next must ask for nothing */

    /* Reads do not wake a model, and say so through the routing. */
    if (const auto cold_health = client.Get("/health?model=coding")) {
        CHECK_EQ(cold_health->status, 503);
        const json j = json::parse(cold_health->body, nullptr, false);
        CHECK_EQ(j.value("model", ""), "flashnext");
        CHECK_EQ(j.value("via", ""), "coding");
    } else CHECK(false);

    if (const auto cards = client.Get("/v1/models")) {
        const json data = json::parse(cards->body)["data"];
        const json* coding = find_card(data, "coding");
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "flashnext");
            CHECK_EQ(coding->value("state", ""), "cold");
        }
    } else CHECK(false);
    CHECK(demanded.empty());   /* the reads above woke nothing */

    /* The single card of a virtual id describes the member it routes to, under the name that
     * was asked -- cold as well as resident (§8.5). */
    struct CardCase { const char* path; const char* id; bool check_state; };
    for (const CardCase& tc : { CardCase{ "/v1/models/coding", "coding", true },
                                CardCase{ "/v1/models/assist", "assist", false } }) {
        const auto card = client.Get(tc.path);
        CHECK(card != nullptr);
        if (!card) continue;
        CHECK_EQ(card->status, 200);
        const json j = json::parse(card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), tc.id);
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "flashnext");
        if (tc.check_state) CHECK_EQ(j.value("state", ""), "cold");
    }

    front.attach("qwen", {}, qwen.srv.get());
    /* The resident member answers -- under its own name: the body named `coding` or `assist`,
     * the server serves `qwen`, and the adapter-less rewrite is what made them meet. */
    for (const char* name : { "coding", "assist" }) {
        r = client.Post("/v1/completions", comp_body(name), "application/json");
        CHECK(r != nullptr);
        if (r) {
            CHECK_EQ(r->status, 200);
            CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "qwen");
        }
    }
    if (const auto warm_cards = client.Get("/v1/models")) {
        const json data = json::parse(warm_cards->body)["data"];
        const json* coding = find_card(data, "coding");
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "qwen");
            CHECK_EQ(coding->value("state", ""), "resident");
        }
    }
    /* Once a member is resident the reads route through it: health answers through the member
     * and still says which id was asked; the single card keeps the markers. */
    if (const auto warm_health = client.Get("/health?model=coding")) {
        CHECK_EQ(warm_health->status, 200);
        CHECK_EQ(json::parse(warm_health->body, nullptr, false).value("via", ""), "coding");
    } else CHECK(false);
    if (const auto warm_card = client.Get("/v1/models/coding")) {
        CHECK_EQ(warm_card->status, 200);
        const json j = json::parse(warm_card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), "coding");
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "qwen");
    } else CHECK(false);

    /* The member's own name keeps its force-load semantics: flashnext is cold and naming it
     * demands flashnext, not the resident qwen. */
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("flashnext"), "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    CHECK(!demanded.empty());
    if (!demanded.empty()) CHECK_EQ(demanded.front_or_empty(), "flashnext");
}

/* The pool is a preference order: its front answers among co-resident members, demand steps
 * over a failed preference whose retry is pending, and an all-failed pool refuses by its front. */
TEST(a_virtual_id_follows_the_pool_preference_order) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {}, 300, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);

    /* Co-resident members: qwen opened first, yet flashnext -- the front of the pool -- takes the
     * request the moment it is open too. */
    front.attach("qwen", {}, qwen.srv.get());
    front.attach("flashnext", {}, flashnext.srv.get());
    auto r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 200);
        CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "flashnext");
    }

    /* A failed front is not demanded while its retry is pending: the request asks the next
     * preference and waits on it instead. */
    CHECK(front.detach("flashnext", 5000));
    front.fail("flashnext", "boom", 60000);
    CHECK(front.detach("qwen", 5000));
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 503);
        CHECK(r->body.find("routes to 'qwen'") != std::string::npos);
    }
    CHECK(demanded.contains("qwen"));
    CHECK(!demanded.contains("flashnext"));

    /* Every preference failed within its window: the refusal names the front of the pool and
     * carries its Retry-After -- demand stays quiet until a retry opens. */
    front.fail("qwen", "boom", 60000);
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 503);
        CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
        CHECK(r->has_header("Retry-After"));
    }
    CHECK(demanded.empty());
}

/* With balance, co-resident members share the load: a request goes to the open member with the
 * fewest responses in flight, so a second copy of a model on another card takes requests while the
 * first is busy; on a tie (an idle pool) the front of the pool still answers. */
TEST(a_balanced_virtual_id_routes_to_its_least_busy_open_member) {
    Fixture gpu0(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "embed-gpu0"; }});
    Fixture gpu1(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "embed-gpu1"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("embed-gpu0", {}, 300, false);
    front.add("embed-gpu1", {}, 300, false);
    front.add("embed", {}, 300, false, {"embed-gpu0", "embed-gpu1"}, false, 0, /*balance=*/true);
    front.add("embed-ordered", {}, 300, false, {"embed-gpu0", "embed-gpu1"});
    REQUIRE(lf.start());
    front.attach("embed-gpu0", {}, gpu0.srv.get());
    front.attach("embed-gpu1", {}, gpu1.srv.get());
    auto answered_by = [&](httplib::Client& c) {
        auto r = c.Post("/v1/completions", comp_body("embed"), "application/json");
        return r && r->status == 200 ? json::parse(r->body, nullptr, false).value("model", "")
                                     : std::string("(failed)");
    };

    /* Idle: the front of the pool answers. */
    httplib::Client client = lf.client(10);
    CHECK_EQ(answered_by(client), "embed-gpu0");

    /* A request that never finishes holds gpu0 (its client gives up after a second): the next
     * request goes to gpu1, which is idle. A pool without balance still routes to its front,
     * busy or not (a virtual id's activity is the member it routes to). */
    gpu0.sched.reply = "abcdefgh";
    gpu0.sched.hang = true;
    std::thread holder([&] {
        httplib::Client c = lf.client(1);
        (void)answered_by(c);
    });
    REQUIRE(eventually([&] { return front.activity("embed-gpu0").leases == 1; }));
    CHECK_EQ(front.activity("embed").leases, 0);
    CHECK_EQ(front.activity("embed-ordered").leases, 1);
    CHECK_EQ(answered_by(client), "embed-gpu1");
    holder.join();

    /* Both idle again: back to the front. */
    REQUIRE(eventually([&] { return front.activity("embed-gpu0").leases == 0; }));
    gpu0.sched.hang = false;
    CHECK_EQ(answered_by(client), "embed-gpu0");
}

/* A request that joined a member loading follows the handover: whichever member opens first
 * answers it (§8.5), and it is never left waiting on the one that lost the race. */
TEST(a_request_joins_a_loading_member_and_follows_the_first_to_open) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 10000, false);
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", comp_body("coding"), "application/json");
    });
    /* Wait for the request to ask for its member: the demand is its arrival signal. */
    const bool arrived = demanded.wait_any(10);
    CHECK(arrived);
    if (arrived) {
        CHECK_EQ(demanded.front_or_empty(), "flashnext");   /* it asked for the preferred member */
        /* Another request brings qwen up first while flashnext still waits for room: the
         * waiting request re-routes onto the member that opened, rather than sitting through
         * the preferred member's slower load. */
        front.loading("qwen");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        front.attach("qwen", {}, qwen.srv.get());
    }
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "qwen");
    }
}

/* A reload that drops a virtual id removes the name while a request still waits through it:
 * the removal drains behind that wait -- the routing it reads is never freed underneath -- and
 * the request completes on the member it was waiting for. */
TEST(removing_a_virtual_id_drains_behind_a_request_waiting_through_it) {
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", comp_body("coding"), "application/json");
    });
    const bool arrived = demanded.wait_any(10);
    CHECK(arrived);
    if (!arrived) {
        /* Stop first: cutting the listener ends the blocked Post, so the worker can be joined
         * while `client` and `answer` are still alive. */
        front.stop();
        worker.join();
        return;
    }
    /* The reload drops the id mid-wait. The entered flag says the reloader got to the call:
     * the wait has been counted on the virtual name since before the demand fired, so a
     * draining remove cannot return before the attach below no matter how it is scheduled. */
    std::atomic<bool> removed{false};
    std::mutex rm;
    std::condition_variable rcv;
    bool entered = false;
    std::thread reloader([&] {
        {
            std::lock_guard<std::mutex> lk(rm);
            entered = true;
        }
        rcv.notify_all();
        front.remove("coding");
        removed.store(true);
    });
    {
        std::unique_lock<std::mutex> lk(rm);
        CHECK(rcv.wait_for(lk, std::chrono::seconds(10), [&] { return entered; }));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!removed.load());   /* it drains behind the request that waits through the name */
    front.attach("qwen", {}, qwen.srv.get());   /* the member opens and the wait ends */
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "qwen");
    }
    reloader.join();
    CHECK(removed.load());
    /* The dropped id answers 404 to the next request; the member keeps serving its own name. */
    const auto gone = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(gone != nullptr);
    if (gone) CHECK_EQ(gone->status, 404);
    CHECK(!front.is_virtual("coding"));
}

/* `virtual:tail` and `alias:tail` are the member's adapter: it is acquired on the member's
 * server under the tail's own name, and the lease is counted under that member's adapter
 * exactly as `member:tail` would be. */
TEST(an_adapter_named_through_a_virtual_id_is_counted_on_the_member) {
    std::mutex gm;
    std::string acquired;
    Fixture qwen(Fixture::Tweak{[&](ServerOptions& o, Deps&) {
        o.model_id = "qwen";
        o.lora_names = [] { return std::vector<std::string>{"sql"}; };
        o.lora_acquire = [&](const std::string& m, int32_t*, uint64_t*, std::shared_ptr<void>*) {
            if (m != "sql") return (int)RAD_E_INVAL;
            std::lock_guard<std::mutex> lk(gm);
            acquired = m;
            return (int)RAD_OK;
        };
        o.lora_load = [](const std::string&, const std::string&, std::string* e) {
            *e = "the fake loads nothing"; return (int)RAD_E_INVAL;
        };
    }});
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("qwen", {}, 10000, false);
    front.add("coding", {"assist"}, 10000, false, {"qwen"});
    front.attach("qwen", {}, qwen.srv.get());
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    /* The fake scheduler takes requests and leaves them for the test: the request rests inside
     * the member with its lease held, which is when the front's books can be read. */
    qwen.sched.manual = true;
    auto seen_n = [&] {
        std::lock_guard<std::mutex> lk(qwen.sched.mu);
        return qwen.sched.seen.size();
    };
    auto probe = [&](const char* model, size_t expect_seen) {
        httplib::Result answer;
        std::thread worker([&] {
            answer = client.Post("/v1/completions", comp_body(model), "application/json");
        });
        const bool got = eventually([&] { return seen_n() == expect_seen; });
        CHECK(got);
        {
            std::lock_guard<std::mutex> lk(gm);
            CHECK_EQ(acquired, "sql");   /* the member is asked for `sql`, not `coding:sql` */
        }
        /* The lease is booked on the member's adapter -- the whole point of the extraction. */
        CHECK_EQ(front.adapter_leases("qwen", "sql"), 1);
        if (got) qwen.sched.finish(seen_n() - 1, Finish::Stop);
        worker.join();
        CHECK(answer != nullptr);
        if (answer) {
            CHECK_EQ(answer->status, 200);
            CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "sql");
        }
    };
    probe("coding:sql", 1);   /* the virtual name */
    probe("assist:sql", 2);   /* and its alias */
    probe("qwen:sql", 3);     /* the member's own base:adapter spelling */
    qwen.sched.manual = false;
    CHECK_EQ(front.adapter_leases("qwen", "sql"), 0);   /* every lease was given back */
}

TEST(health_error_detail_is_gated_behind_operator_rule) {
    LoopbackFront lf(loopback_opts("k"));
    Front& front = lf.front;
    front.add("m", {}, 300, false);
    front.fail("m", "internal detail", 60000);
    front.set_operator_rule([](const HttpRequest& q) {
        return q.authenticated || q.raw_peer.empty();
    });
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    auto check_health = [&](const httplib::Headers& hdr, const char* want_error) {
        const auto r = hdr.empty() ? client.Get("/health?model=m")
                                   : client.Get("/health?model=m", hdr);
        REQUIRE(r != nullptr);
        CHECK_EQ(r->status, 503);
        const json j = json::parse(r->body, nullptr, false);
        REQUIRE(j.is_object());
        if (want_error) CHECK_EQ(j.value("error", ""), std::string(want_error));
        else CHECK(!j.contains("error"));
    };
    check_health({}, nullptr);
    check_health({ { "Authorization", "Bearer k" } }, "internal detail");
    /* Keyless local_operator rule with cross-origin header hides detail too. */
    front.set_operator_rule([](const HttpRequest& q) {
        return local_operator(q, "127.0.0.1", {}, false);
    });
    check_health({ { "Origin", "http://evil.test" } }, nullptr);
}

/* When a client disconnects while Server::handoff_prefill is waiting on the prefill model, the
 * prefill-only request is cancelled on the prefill end and submit_all returns RAD_E_CANCELLED
 * without ever submitting the abandoned prompt to the decode end (blocking and streaming alike). */
TEST(a_client_that_leaves_during_handoff_prefill_cancels_it_and_never_submits_to_decode) {
    ParcelLayout L;
    L.slot_bytes = 64;
    L.block_tokens = 16;
    L.sig = 0x12345678ull;

    Front front(TransportOptions{}, 0);
    Fixture pre(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "pre";
        d.handoff.layout = [L] { return L; };
        d.handoff.take = [L](int64_t from, int64_t to, const ParcelLayout& want) {
            if (want != L) return std::shared_ptr<KVParcel>{};
            auto p = std::make_shared<KVParcel>();
            p->layout = L;
            p->first_token = from;
            p->n_tokens = to;
            return p;
        };
    }});
    pre.sched.manual = true;

    Fixture gen(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "gen";
        d.front = &front;
        d.handoff.prefill_model = "pre";
        d.handoff.layout = [L] { return L; };
        d.handoff.range = [](const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
            if (prompt.size() < 32) return false;
            *from = 0;
            *to = 16;
            return true;
        };
    }});

    front.add("pre", {}, 100, false);
    front.attach("pre", {}, pre.srv.get());
    front.add("gen", {}, 100, false);
    front.attach("gen", {}, gen.srv.get());

    const std::string long_text(40, 'a');
    for (bool streaming : { false, true }) {
        std::atomic<bool> gone{ false };
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = json({{"model", "gen"}, {"prompt", long_text}, {"max_tokens", 8},
                         {"stream", streaming}}).dump();
        req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

        const size_t pre_before = pre.sched.submitted.size();
        HttpResponse res;
        std::thread caller([&] { res = gen.srv->router().dispatch(req); });

        /* Wait until the decode server has submitted the prefix to the prefill end, then hang up. */
        REQUIRE(eventually([&] {
            std::lock_guard<std::mutex> lk(pre.sched.mu);
            return pre.sched.submitted.size() > pre_before;
        }));
        gone.store(true, std::memory_order_release);
        caller.join();

        CHECK_EQ(res.status, 499);
        CHECK(pre.sched.saw_cancel());
        CHECK(gen.sched.submitted.empty());
        CHECK_EQ(gen.srv->in_flight(), 0);
    }
}

TEST(dp_prefill_virtual_pool_routes_by_prefix_hit_least_busy_and_failover) {
    Front front(TransportOptions{}, 0);
    ParcelLayout L;
    L.slot_bytes = 256;
    L.block_tokens = 16;
    L.sig = 0x99;
    L.base_sig = 0x88;
    L.container_sig = 0x77;

    std::atomic<int64_t> hit0{0}, hit1{0};
    std::atomic<bool> refuse0{false}, refuse1{false};
    std::atomic<int> takes0{0}, takes1{0};

    auto make_pre = [&](const std::string& name, std::atomic<int64_t>* hit,
                        std::atomic<bool>* refuse, std::atomic<int>* takes) {
        return std::make_unique<Fixture>(Fixture::Tweak{[&, name, hit, refuse, takes](ServerOptions& o, Deps& d) {
            o.model_id = name;
            d.front = &front;
            d.handoff.layout = [L] { return L; };
            d.handoff.probe_prefix = [hit](const std::vector<int32_t>&) {
                return hit->load(std::memory_order_acquire);
            };
            d.handoff.take = [L, refuse, takes](int64_t from, int64_t to, const ParcelLayout&)
                -> std::shared_ptr<KVParcel> {
                if (refuse->load(std::memory_order_acquire)) return nullptr;
                takes->fetch_add(1);
                auto p = std::make_shared<KVParcel>();
                p->layout = L;
                p->first_token = from;
                p->n_tokens = to;
                p->state.store(KVParcel::Ready, std::memory_order_release);
                return p;
            };
        }});
    };

    auto pre0 = make_pre("pre0", &hit0, &refuse0, &takes0);
    auto pre1 = make_pre("pre1", &hit1, &refuse1, &takes1);
    Fixture gen(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "gen";
        d.front = &front;
        d.handoff.prefill_model = "pre-pool";
        d.handoff.layout = [L] { return L; };
        d.handoff.range = [](const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
            if (prompt.size() < 32) return false;
            *from = 0;
            *to = 16;
            return true;
        };
    }});

    front.add("pre0", {}, 100, false);
    front.attach("pre0", {}, pre0->srv.get());
    front.add("pre1", {}, 100, false);
    front.attach("pre1", {}, pre1->srv.get());
    front.add("pre-pool", {}, 100, false, {"pre0", "pre1"});
    front.add("gen", {}, 100, false);
    front.attach("gen", {}, gen.srv.get());

    /* Verify partner_candidates sees both open replicas. */
    std::vector<Front::PartnerCandidate> cands;
    front.partner_candidates("pre-pool", &cands);
    REQUIRE_EQ(cands.size(), (size_t)2);
    cands.clear();

    const std::string long_text(40, 'a');
    auto send_once = [&]() {
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = json({{"model", "gen"}, {"prompt", long_text}, {"max_tokens", 2}}).dump();
        return gen.srv->router().dispatch(req);
    };

    /* 1. Equal idle replicas with no prefix hit: round-robin distributes across pre0 and pre1. */
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 1);
    CHECK_EQ(takes1.load(), 1);

    /* 2. Prefix affinity: when pre1 holds a prefix hit, requests route to pre1. */
    hit0.store(0);
    hit1.store(16);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 1);
    CHECK_EQ(takes1.load(), 3);

    /* 3. Pool failover: if preferred replica pre1's pool is full (refuse1), failover to pre0! */
    refuse1.store(true);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 2);
    CHECK_EQ(takes1.load(), 3);

    /* 4. Concurrent 4-thread arrival with no prefix hits must split exactly 2-2 across pre0/pre1
     *    even while take() has latency (no quiet-lease pollution or thundering herd). */
    refuse1.store(false);
    hit0.store(0);
    hit1.store(0);
    const int base0 = takes0.load(), base1 = takes1.load();
    std::vector<std::thread> workers;
    std::atomic<int> ok_cnt{0};
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&]() {
            if (send_once().status == 200) ok_cnt.fetch_add(1);
        });
    }
    for (auto& w : workers) w.join();
    CHECK_EQ(ok_cnt.load(), 4);
    CHECK_EQ(takes0.load() - base0, 2);
    CHECK_EQ(takes1.load() - base1, 2);
    /* Active DP pool members must record uses/last_used_ns so idle-park sees handoff traffic. */
    CHECK(front.activity("pre0").uses >= 2);
    CHECK(front.activity("pre1").uses >= 2);
}

TEST(non_streaming_lease_aborts_promptly_when_client_disconnects) {
    Front front(TransportOptions{}, 0);
    front.add("cold-m", {}, 30000, false);
    std::atomic<int> demands{0};
    front.set_demand([&](const std::string&) { demands.fetch_add(1); });

    std::atomic<bool> gone{false};
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"cold-m","prompt":"hi","max_tokens":4})";
    req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

    HttpResponse res;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread caller([&] { res = front.forward(std::move(req)); });
    REQUIRE(eventually([&] { return front.activity("cold-m").waiting == 1; }));
    gone.store(true, std::memory_order_release);
    caller.join();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    CHECK_EQ(res.status, 499);
    CHECK_EQ(front.activity("cold-m").waiting, 0);
    CHECK(elapsed_ms < 2000);
}

TEST(virtual_pool_prefers_parked_member_over_cold_member) {
    Front front(TransportOptions{}, 0);
    front.add("m-cold", {}, 500, false);
    front.add("m-parked", {}, 500, false);
    front.set_parked("m-parked", true);
    front.add("pool", {}, 500, false, {"m-cold", "m-parked"});

    std::string demanded;
    std::mutex mu;
    front.set_demand([&](const std::string& name) {
        std::lock_guard<std::mutex> lk(mu);
        if (demanded.empty()) demanded = name;
    });

    std::atomic<bool> gone{false};
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"pool","prompt":"hi","max_tokens":4})";
    req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

    std::thread caller([&] { (void)front.forward(std::move(req)); });
    REQUIRE(eventually([&] {
        std::lock_guard<std::mutex> lk(mu);
        return !demanded.empty();
    }));
    gone.store(true, std::memory_order_release);
    caller.join();
    CHECK_EQ(demanded, "m-parked");
}

TEST(prefix_cache_save_does_not_wake_cold_model) {
    Front front(TransportOptions{}, 0);
    front.add("cold-m", {}, 500, false);
    std::atomic<int> demands{0};
    front.set_demand([&](const std::string&) { demands.fetch_add(1); });

    HttpRequest req;
    req.method = "POST";
    req.path = "/admin/prefix-cache/save";
    req.body = R"({"model":"cold-m"})";
    const HttpResponse res = front.forward(std::move(req));
    CHECK_EQ(res.status, 409);
    CHECK_EQ(demands.load(), 0);
}

TEST(health_is_200_for_a_cold_optional_solo_model) {
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("solo", {}, 500, /*required=*/false);
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    const auto overall = client.Get("/health");
    REQUIRE(overall != nullptr);
    CHECK_EQ(overall->status, 200);
    const json oj = json::parse(overall->body);
    CHECK_EQ(oj.value("status", ""), "ok");
    CHECK_EQ(oj["models"].value("solo", ""), "cold");

    const auto one = client.Get("/health?model=solo");
    REQUIRE(one != nullptr);
    CHECK_EQ(one->status, 503);
    CHECK_EQ(json::parse(one->body).value("status", ""), "cold");
    CHECK(demanded.empty());
}

RAD_TEST_MAIN()
