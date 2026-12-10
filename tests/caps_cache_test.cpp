/* caps_cache_test.cpp -- capabilities remembered across restarts (core/fleet/caps_cache.h): a
 * model's last-open capabilities describe its cold card while the engine, its configuration and
 * file are unchanged, and nothing otherwise. No device, no model: a scratch file stands in for the
 * weights. */
#include "rad_test.h"

#include "fleet/caps_cache.h"
#include "fleet/config.h"

#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>

using namespace rad;

namespace {

std::string scratch(const char* tag) {
    return radtest::tmp_path(std::string("rad_caps_cache_") + tag + "_" + std::to_string(::getpid()));
}

void write(const std::string& path, const std::string& text) { std::ofstream(path) << text; }

}  // namespace

TEST(remembered_capabilities_follow_the_engine_configuration_and_file) {
    const std::string weights = scratch("model"), file = scratch("cache");
    std::remove(file.c_str());
    write(weights, "weights");
    fleet::ModelEntry e;
    e.name = "painter";
    e.cfg.model = weights;
    e.args = { "--tp", "1" };
    const std::string caps = R"({"image_generation":true})";
    {
        fleet::CapsCache cache(file);
        CHECK(cache.recall(e).empty());
        cache.remember("painter", caps);
        cache.remember("unknown", caps);  /* never configured: not kept */
    }
    {
        fleet::CapsCache cache(file);
        CHECK_EQ(cache.recall(e), caps);
        fleet::ModelEntry other = e;
        other.name = "unknown";
        CHECK(cache.recall(other).empty());
        fleet::ModelEntry changed = e;
        changed.args = { "--tp", "2" };
        CHECK(cache.recall(changed).empty());
    }
    {
        /* Written by another engine version: its capabilities may differ from this one's. */
        std::ifstream in(file);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string ours = std::string("\\\"engine\\\":\\\"") + RAD_VERSION + "\\\"";
        const size_t at = text.find(ours);
        CHECK(at != std::string::npos);
        write(file, text.replace(at, ours.size(), "\\\"engine\\\":\\\"0.0.0\\\""));
        CHECK(fleet::CapsCache(file).recall(e).empty());
    }
    write(weights, "new weights");
    CHECK(fleet::CapsCache(file).recall(e).empty());
    CHECK(fleet::CapsCache("").recall(e).empty());
    std::remove(weights.c_str());
    std::remove(file.c_str());
}

TEST(caps_cache_handles_corrupt_entries_and_plugin_options_in_identity) {
    const std::string weights = scratch("model2"), file = scratch("cache2");
    std::remove(file.c_str());
    write(weights, "weights2");
    /* Non-string identity and non-object caps must not throw or abort startup. */
    write(file, R"({"bad_id":{"identity":123,"caps":{"chat":true}},"bad_caps":{"identity":"x","caps":[1,2]}})");
    {
        fleet::CapsCache cache(file);
        fleet::ModelEntry e;
        e.name = "bad_id";
        e.cfg.model = weights;
        CHECK(cache.recall(e).empty());
    }
    fleet::ModelEntry e;
    e.name = "m";
    e.cfg.model = weights;
    e.cfg.plugin_options["plug"]["mode"].value = "a";
    const std::string caps = R"({"chat":true})";
    {
        fleet::CapsCache cache(file);
        CHECK(cache.recall(e).empty());
        cache.remember("m", caps);
    }
    {
        fleet::CapsCache cache(file);
        CHECK_EQ(cache.recall(e), caps);
        fleet::ModelEntry changed = e;
        changed.cfg.plugin_options["plug"]["mode"].value = "b";
        CHECK(cache.recall(changed).empty());
    }
    std::remove(weights.c_str());
    std::remove(file.c_str());
}

RAD_TEST_MAIN()
