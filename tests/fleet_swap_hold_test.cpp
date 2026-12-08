/* Behavioral tests for scheduler.swap-hold on Fleet::swap_held, residents, passing_on,
 * make_host_room, reload and WaitClock. */
#include "rad_test.h"
#include "engine_priv.h"
#include "server/server.h"
#include "../core/fleet/fleet.cpp"

#include <fstream>
#include <optional>

namespace rad::fleet {
namespace {

struct FleetSwapHoldTestAccess {
    struct Fixture {
        std::unique_ptr<Fleet> fleet;
        std::unique_ptr<server::Server> srv;
        Fleet::Model* primary = nullptr;
        Fleet::Model* secondary = nullptr;
    };

    static void init_fixture(const std::string& extra_scheduler, Fixture* f) {
        std::string yaml;
        if (!extra_scheduler.empty()) yaml += "scheduler: {" + extra_scheduler + "}\n";
        yaml += "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "swap-hold.yaml", &config), RAD_OK);
        f->fleet = std::make_unique<Fleet>(config);
        for (const auto& entry : config.models)
            f->fleet->front_.add(entry.name, {}, config.load_timeout_ms, false);
        f->srv = std::make_unique<server::Server>(server::Deps{}, server::ServerOptions{});
        f->fleet->front_.attach("primary", {}, f->srv.get());
        f->primary = f->fleet->find("primary");
        f->secondary = f->fleet->find("secondary");
        REQUIRE(f->primary != nullptr);
        REQUIRE(f->secondary != nullptr);
        f->primary->engine = std::make_shared<Engine>(f->primary->entry.cfg);
        f->primary->resident = true;
        f->primary->cards = { 0 };
        /* Long past the 5-30 s residency quantum. */
        f->primary->on_ns = 1;
    }

    static void off_by_default() {
        Fixture f;
        init_fixture("", &f);
        REQUIRE(f.fleet != nullptr);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");
        CHECK_EQ(act.leases, 1);
        CHECK(!f.fleet->in_quantum(*f.primary, act, now));
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));

        const std::vector<Resident> res = f.fleet->residents(f.secondary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK(res[0].busy);
        CHECK(!res[0].keep);
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
    }

    static void holds_busy_until_idle_or_limit() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        REQUIRE(f.fleet != nullptr);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));

        /* Before the waiter starts its wait (choose_cards), swap_held holds the busy model. */
        {
            const uint64_t now = rad_mono_ns();
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }

        /* Under the 5 s limit: still held. */
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 4000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }

        /* At or past the 5 s limit: hold expires so eviction proceeds. */
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }

        /* Once the busy model finishes its lease, it releases immediately even inside the 5 s window. */
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
            lease.reset();
            const auto act = f.fleet->front_.activity("primary");
            CHECK_EQ(act.leases, 0);
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].busy);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }
    }

    static void holds_queued_waiters_without_lease() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        REQUIRE(f.fleet != nullptr);
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
        server::Front::Activity queued{};
        queued.leases = 0;
        queued.waiting = 1;
        CHECK(f.fleet->swap_held(*f.primary, queued, f.secondary, now));
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->swap_held(*f.primary, queued, f.secondary, now));
    }

    static void skips_pinned_and_parked() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        REQUIRE(f.fleet != nullptr);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");

        f.primary->entry.pin = true;
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        f.primary->entry.pin = false;

        f.primary->parked = true;
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        f.primary->parked = false;

        CHECK(!f.fleet->swap_held(*f.primary, act, nullptr, now));
    }

    static void make_host_room_honors_swap_hold() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        REQUIRE(f.fleet != nullptr);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);

        /* Ask for more host memory than exists so make_host_room reaches the take_busy loop.
         * While primary is swap-held, make_host_room must not unload it. */
        const int64_t huge = (int64_t)1 << 50;
        CHECK(!f.fleet->make_host_room(huge, f.secondary, /*force=*/true,
                                       /*unload_parked=*/true, /*take_busy=*/true));
        CHECK(f.primary->resident);
        CHECK(f.primary->engine != nullptr);

        /* Once the wait reaches swap-hold, make_host_room unloads the busy primary. */
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->make_host_room(huge, f.secondary, /*force=*/true,
                                       /*unload_parked=*/true, /*take_busy=*/true));
        CHECK(!f.primary->resident);
    }

    static void reload_updates_swap_hold() {
        const std::string path = radtest::tmp_path("fleet-swap-hold-reload.yaml");
        auto make_yaml = [](const std::string& sched) {
            return "scheduler: {" + sched + "}\n"
                   "models:\n  primary:\n    model: /m/primary.rad\n"
                   "  secondary:\n    model: /m/secondary.rad\n";
        };
        const std::string initial = make_yaml("swap-hold: 0");
        FleetConfig cfg;
        REQUIRE_EQ(parse(initial, "swap-hold-reload.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& entry : cfg.models)
            fleet.front_.add(entry.name, entry.aliases, cfg.load_timeout_ms, false);
        CHECK_EQ(fleet.fc_.swap_hold_ms, 0);

        {
            std::ofstream out(path);
            out << make_yaml("swap-hold: 15s");
        }
        CHECK(fleet.reload().empty());
        CHECK_EQ(fleet.fc_.swap_hold_ms, 15000);
    }

    static void wait_clock_reentrant_across_sequential_waits() {
        std::atomic<uint64_t> stamp{ 0 };
        {
            std::optional<WaitClock> outer;
            outer.emplace(stamp);
            const uint64_t first = stamp.load(std::memory_order_relaxed);
            CHECK(first > 0);
            {
                const WaitClock phase1(stamp);
                CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
            }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
            {
                const WaitClock phase2(stamp);
                CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
            }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
        }
        CHECK_EQ(stamp.load(std::memory_order_relaxed), 0u);
    }

    static void together_group_preserves_keep_from_non_first_member() {
        const std::string yaml =
            "scheduler: {swap-hold: 5s}\n"
            "groups:\n  pair: {together: [primary, secondary]}\n"
            "models:\n"
            "  primary:\n    model: /m/primary.rad\n"
            "  secondary:\n    model: /m/secondary.rad\n"
            "  tertiary:\n    model: /m/tertiary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "together-keep.yaml", &config), RAD_OK);
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, {}, config.load_timeout_ms, false);
        server::Server srv1(server::Deps{}, server::ServerOptions{});
        server::Server srv2(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &srv1);
        fleet.front_.attach("secondary", {}, &srv2);
        Fleet::Model* primary = fleet.find("primary");
        Fleet::Model* secondary = fleet.find("secondary");
        Fleet::Model* tertiary = fleet.find("tertiary");
        REQUIRE(primary != nullptr && secondary != nullptr && tertiary != nullptr);
        primary->engine = std::make_shared<Engine>(primary->entry.cfg);
        primary->resident = true;
        primary->cards = { 0 };
        primary->on_ns = 1;
        secondary->engine = std::make_shared<Engine>(secondary->entry.cfg);
        secondary->resident = true;
        secondary->cards = { 0 };
        secondary->on_ns = 1;

        /* Primary (member 0) is idle (keep == false), while secondary (member 1) has an active
         * lease under swap-hold (keep == true). Merging the together group must preserve keep. */
        auto lease = fleet.front_.hold_active_job(&srv2);
        REQUIRE(bool(lease));
        const std::vector<Resident> res = fleet.residents(tertiary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK_EQ(res[0].members.size(), 2u);
        CHECK(res[0].busy);
        CHECK(res[0].keep);
    }
};

}  // namespace
}  // namespace rad::fleet

TEST(swap_hold_off_by_default) {
    rad::fleet::FleetSwapHoldTestAccess::off_by_default();
}

TEST(swap_hold_keeps_busy_model_until_idle_or_limit) {
    rad::fleet::FleetSwapHoldTestAccess::holds_busy_until_idle_or_limit();
}

TEST(swap_hold_holds_queued_waiters_without_lease) {
    rad::fleet::FleetSwapHoldTestAccess::holds_queued_waiters_without_lease();
}

TEST(swap_hold_skips_pinned_and_parked) {
    rad::fleet::FleetSwapHoldTestAccess::skips_pinned_and_parked();
}

TEST(swap_hold_make_host_room_honors_hold_then_unloads) {
    rad::fleet::FleetSwapHoldTestAccess::make_host_room_honors_swap_hold();
}

TEST(swap_hold_reload_updates_duration) {
    rad::fleet::FleetSwapHoldTestAccess::reload_updates_swap_hold();
}

TEST(wait_clock_is_reentrant_across_sequential_waits) {
    rad::fleet::FleetSwapHoldTestAccess::wait_clock_reentrant_across_sequential_waits();
}

TEST(together_group_preserves_keep_from_non_first_member) {
    rad::fleet::FleetSwapHoldTestAccess::together_group_preserves_keep_from_non_first_member();
}

RAD_TEST_MAIN()
