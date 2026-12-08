/* plugin_options_test.cpp -- plugin options (core/plugin/options.h, rad_abi.h "plugin options",
 * docs/GUIDE.md "Plugin options").
 *
 *   Declared   a plugin's RadOptionSpec table is read at load and checked; an unusable table
 *              refuses the plugin by name
 *   Scanned    the declarations are readable without opening a library, for `--check`
 *   Read       radiance.yaml's `plugin-options:` (top level and per model) reaches Config with each
 *              value's line, and a model's value overlays the server-wide one option by option
 *   Resolved   model, else server-wide, else the plugin's default; unknown plugin, key and bad
 *              values are refused with the file, line and the closest known name
 *   Delivered  a kernel's init sees `option.<key>`, an architecture plugin's probe sees
 *              RadModelMeta::options, per engine
 *
 * The plugins are core/plugin/testplugin/optplugin.cc. No device, no model.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "fleet/config.h"
#include "fleet/fleet.h"
#include "plugin/options.h"
#include "plugin/registry.h"
#include "rad_plugin.h"

#include <dlfcn.h>
#include <unistd.h>

#include <filesystem>
#include <string>
#include <vector>

using namespace rad;
namespace fs = std::filesystem;

namespace {

std::string opts_dir()     { return home() + "/testkernels/opts"; }
std::string noopen_dir()   { return home() + "/testkernels/opts-noopen"; }
std::string badopts_dir()  { return home() + "/testkernels/bad-opts"; }
std::string archopts_dir() { return home() + "/testarch/opts"; }

OptionSpec spec(const char* key, int type, const char* deflt, std::vector<std::string> values = {}) {
    OptionSpec s;
    s.key = key;
    s.type = type;
    s.deflt = deflt;
    s.values = std::move(values);
    return s;
}

/* One plugin declaring one option of every type, as optplugin.cc does. */
std::vector<PluginOptionSchema> declared() {
    return { { "exl3i", { spec("int8-verify", RAD_OPT_ENUM, "auto", { "auto", "on", "off" }),
                          spec("enabled", RAD_OPT_BOOL, "true"),
                          spec("block-rows", RAD_OPT_INT, "64"),
                          spec("scale", RAD_OPT_FLOAT, "0.5"),
                          spec("label", RAD_OPT_STRING, "plain") } },
             { "quiet", {} } };
}

PluginOptionSetting setting(const char* value, const char* where, const char* path, bool model) {
    PluginOptionSetting s;
    s.value = value;
    s.where = where;
    s.path = path;
    s.per_model = model;
    return s;
}

int yload(const std::string& text, fleet::FleetConfig* out) {
    return fleet::parse(text, "fleet.yaml", out);
}

const char* kOneModel = "models:\n  m:\n    model: /m/m.rad\n";

}  // namespace

/* ------------------------------------------------------------------ declared */

TEST(declarations_are_checked_for_keys_types_enums_and_defaults) {
    CHECK_EQ(check_option_specs(declared()[0].options), "");

    CHECK(check_option_specs({ spec("Bad", RAD_OPT_INT, "1") }).find("not a key") != std::string::npos);
    CHECK(check_option_specs({ spec("-x", RAD_OPT_INT, "1") }).find("not a key") != std::string::npos);
    CHECK(check_option_specs({ spec("", RAD_OPT_INT, "1") }).find("not a key") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_INT, "1"), spec("a", RAD_OPT_INT, "2") })
              .find("twice") != std::string::npos);
    CHECK(check_option_specs({ spec("a", 99, "1") }).find("not one of the RAD_OPT_") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_ENUM, "x") }).find("no values") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_ENUM, "c", { "a", "b" }) })
              .find("default 'c'") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_ENUM, "a", { "a", "a" }) }).find("twice") !=
          std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_INT, "1", { "a" }) }).find("only an enum") !=
          std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_INT, "one") }).find("default 'one'") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_BOOL, "yes") }).find("true or false") != std::string::npos);
    CHECK(check_option_specs({ spec("a", RAD_OPT_FLOAT, "nan") }).find("a number") != std::string::npos);
}

TEST(a_value_parses_as_the_type_the_plugin_declared) {
    OptionValue v;
    std::string why;
    CHECK(parse_option_value(spec("a", RAD_OPT_BOOL, "true"), "False", &v, &why));
    CHECK_EQ(v.i, 0);
    CHECK(parse_option_value(spec("a", RAD_OPT_BOOL, "true"), "true", &v, &why));
    CHECK_EQ(v.i, 1);
    CHECK(!parse_option_value(spec("a", RAD_OPT_BOOL, "true"), "1", &v, &why));
    CHECK_EQ(why, "takes true or false, not '1'");

    CHECK(parse_option_value(spec("a", RAD_OPT_INT, "1"), "-12", &v, &why));
    CHECK_EQ(v.i, -12);
    CHECK(!parse_option_value(spec("a", RAD_OPT_INT, "1"), "1.5", &v, &why));
    CHECK(!parse_option_value(spec("a", RAD_OPT_INT, "1"), "", &v, &why));
    CHECK(!parse_option_value(spec("a", RAD_OPT_INT, "1"), "99999999999999999999", &v, &why));

    CHECK(parse_option_value(spec("a", RAD_OPT_FLOAT, "1"), "2.5e-1", &v, &why));
    CHECK_NEAR(v.f, 0.25, 1e-12);
    CHECK(!parse_option_value(spec("a", RAD_OPT_FLOAT, "1"), "inf", &v, &why));
    CHECK(!parse_option_value(spec("a", RAD_OPT_FLOAT, "1"), "x", &v, &why));

    const OptionSpec e = spec("a", RAD_OPT_ENUM, "auto", { "auto", "on", "off" });
    CHECK(parse_option_value(e, "off", &v, &why));
    CHECK_EQ(v.s, "off");
    CHECK(!parse_option_value(e, "On", &v, &why));
    CHECK_EQ(why, "takes auto, on, off, not 'On'");

    CHECK(parse_option_value(spec("a", RAD_OPT_STRING, "x"), "any text, 1:2", &v, &why));
    CHECK_EQ(v.s, "any text, 1:2");
}

TEST(a_plugin_declaring_options_is_read_at_load) {
    Registry r;
    REQUIRE_OK(r.load_dir(opts_dir(), {}));
    const Plugin* p = r.plugin("radtest_opts");
    REQUIRE(p != nullptr);
    REQUIRE_EQ(p->options.size(), (size_t)5);
    CHECK_EQ(p->options[0].key, "verify");
    CHECK_EQ(p->options[0].type, RAD_OPT_ENUM);
    CHECK_EQ(p->options[0].deflt, "auto");
    CHECK_EQ(join(p->options[0].values, ","), "auto,on,off");
    CHECK_EQ(p->options[0].help, "int8 verify pass: auto picks by model");
    CHECK_EQ(p->options[2].key, "block-rows");
    CHECK_EQ(p->options[2].type, RAD_OPT_INT);
    CHECK_EQ(p->options[4].type, RAD_OPT_STRING);

    /* A plugin without the export declares none, and loads as before. */
    Registry base;
    REQUIRE_OK(base.load_dir(home() + "/testkernels", { "radtest_base" }));
    REQUIRE(base.plugin("radtest_base") != nullptr);
    CHECK(base.plugin("radtest_base")->options.empty());
}

TEST(unusable_declarations_refuse_the_plugin_by_name) {
    const char* want[] = { "not a value of it", "is not a key", "only one of rad_plugin_option_count",
                           "only an enum" };
    for (int n = 1; n <= 4; ++n) {
        Registry r;
        int st = RAD_OK;
        const std::string err = stderr_of([&] {
            st = r.load_plugin(badopts_dir() + "/radtest_badopt_" + std::to_string(n) + ".so", 0);
        });
        CHECK_EQ(st, RAD_E_INVAL);
        CHECK(err.find("radtest_badopt") != std::string::npos);
        CHECK(err.find(want[n - 1]) != std::string::npos);
        CHECK(r.plugins().empty());
    }
}

/* ------------------------------------------------------------------ scanned */

TEST(a_scan_reads_declarations_without_opening_or_registering_a_library) {
    /* radtest_opts_noopen refuses at rad_plugin_open: a load drops it, a scan never gets that far. */
    {
        Registry r;
        int st = RAD_OK;
        const std::string err = stderr_of([&] { st = r.load_dir(noopen_dir(), {}); });
        CHECK(st < 0);
        CHECK(r.plugins().empty());
        CHECK(err.find("refused to open") != std::string::npos);
    }
    Registry r;
    std::vector<PluginOptionSchema> out;
    CHECK_OK(r.scan_options({ noopen_dir() }, {}, &out));
    REQUIRE_EQ(out.size(), (size_t)1);
    CHECK_EQ(out[0].plugin, "radtest_opts_noopen");
    CHECK_EQ(out[0].options.size(), (size_t)5);
    CHECK(r.plugins().empty());
    CHECK(r.rows().empty());

    /* The hierarchy leaves out what a load would: a kernel library `kernels:` does not name. */
    Registry r2;
    CHECK_OK(r2.scan_options({ opts_dir(), noopen_dir() }, { "radtest_opts" }, &out));
    REQUIRE_EQ(out.size(), (size_t)1);
    CHECK_EQ(out[0].plugin, "radtest_opts");

    /* The same set of libraries then loads normally in a registry that scanned nothing. */
    Registry r3;
    CHECK_OK(r3.load_dir(opts_dir(), {}));
    CHECK(r3.plugin("radtest_opts") != nullptr);
}

/* ------------------------------------------------------------------ read from the file */

TEST(the_reader_keeps_each_setting_with_its_line_and_path) {
    fleet::FleetConfig fc;
    REQUIRE_OK(yload("plugin-options:\n"
                     "  exl3i:\n"
                     "    int8-verify: auto\n"
                     "    block-rows: 32\n"
                     "models:\n"
                     "  m:\n"
                     "    model: /m/m.rad\n"
                     "    plugin-options:\n"
                     "      exl3i: {int8-verify: \"on\"}\n"
                     "      other: {x: 1.5}\n",
                     &fc));
    REQUIRE_EQ(fc.models.size(), (size_t)1);
    const PluginOptionSettings& s = fc.models[0].cfg.plugin_options;
    REQUIRE_EQ(s.size(), (size_t)2);
    const PluginOptionSetting& v = s.at("exl3i").at("int8-verify");
    CHECK_EQ(v.value, "on");
    CHECK(v.per_model);
    CHECK_EQ(v.path, "models.m.plugin-options.exl3i.int8-verify");
    CHECK_EQ(v.where, "fleet.yaml:9");
    const PluginOptionSetting& b = s.at("exl3i").at("block-rows");
    CHECK_EQ(b.value, "32");
    CHECK(!b.per_model);
    CHECK_EQ(b.path, "plugin-options.exl3i.block-rows");
    CHECK_EQ(b.where, "fleet.yaml:4");
    CHECK_EQ(s.at("other").at("x").value, "1.5");
}

TEST(a_models_options_overlay_the_server_wide_ones_option_by_option) {
    fleet::FleetConfig fc;
    REQUIRE_OK(yload("plugin-options: {p: {a: 1, b: 2}}\n"
                     "models:\n"
                     "  one:\n"
                     "    model: /m/1.rad\n"
                     "    plugin-options: {p: {b: 3}, q: {c: 4}}\n"
                     "  two:\n"
                     "    model: /m/2.rad\n",
                     &fc));
    REQUIRE_EQ(fc.models.size(), (size_t)2);
    const PluginOptionSettings& one = fc.models[0].cfg.plugin_options;
    CHECK_EQ(one.at("p").at("a").value, "1");
    CHECK(!one.at("p").at("a").per_model);
    CHECK_EQ(one.at("p").at("b").value, "3");
    CHECK(one.at("p").at("b").per_model);
    CHECK_EQ(one.at("q").at("c").value, "4");
    /* A model that names none has the server-wide level unchanged. */
    const PluginOptionSettings& two = fc.models[1].cfg.plugin_options;
    CHECK_EQ(two.at("p").at("b").value, "2");
    CHECK_EQ(two.size(), (size_t)1);

    /* A file that sets none has none, and loads as before. */
    fleet::FleetConfig none;
    REQUIRE_OK(yload(kOneModel, &none));
    CHECK(none.models[0].cfg.plugin_options.empty());
}

TEST(the_reader_refuses_malformed_plugin_options_by_line) {
    auto err_of = [](const std::string& yaml) {
        fleet::FleetConfig fc;
        int st = RAD_OK;
        const std::string err = stderr_of([&] { st = yload(yaml, &fc); });
        CHECK_EQ(st, RAD_E_INVAL);
        return err;
    };
    /* Not a mapping, at either level. */
    CHECK(err_of(std::string(kOneModel) + "    plugin-options: [a]\n")
              .find("plugin-options must be a mapping") != std::string::npos);
    CHECK(err_of("plugin-options:\n  p: 3\nmodels:\n  m:\n    model: /m/m.rad\n")
              .find("fleet.yaml:2: plugin-options.p takes a mapping of option keys") != std::string::npos);
    /* A value that is a structure or missing. */
    CHECK(err_of("plugin-options:\n  p:\n    a: [1]\nmodels:\n  m:\n    model: /m/m.rad\n")
              .find("fleet.yaml:3: plugin-options.p.a takes a single value") != std::string::npos);
    CHECK(err_of("plugin-options:\n  p:\n    a:\nmodels:\n  m:\n    model: /m/m.rad\n")
              .find("plugin-options.p.a needs a value") != std::string::npos);
    /* An option given twice. */
    CHECK(err_of(std::string(kOneModel) + "    plugin-options:\n      p:\n        a: 1\n        a: 2\n")
              .find("models.m.plugin-options.p.a is given twice") != std::string::npos);
    /* Defaults carry no plugin-options: the top level is the server-wide level. */
    CHECK(err_of("defaults:\n  plugin-options: {p: {a: 1}}\nmodels:\n  m:\n    model: /m/m.rad\n")
              .find("top-level plugin-options") != std::string::npos);
    /* A virtual id configures no engine. */
    CHECK(err_of("models:\n  m:\n    model: /m/m.rad\n  v:\n    pool: [m]\n"
                 "    plugin-options: {p: {a: 1}}\n")
              .find("belongs to a model") != std::string::npos);
    /* A top-level key near it is still suggested. */
    CHECK(err_of(std::string(kOneModel) + "plugin-option: {}\n").find("plugin-options") !=
          std::string::npos);
}

/* ------------------------------------------------------------------ resolved */

TEST(resolution_takes_the_model_then_the_server_wide_value_then_the_default) {
    PluginOptionSettings s;
    s["exl3i"]["int8-verify"] = setting("on", "f.yaml:3", "plugin-options.exl3i.int8-verify", false);
    s["exl3i"]["block-rows"]  = setting("8", "f.yaml:9", "models.m.plugin-options.exl3i.block-rows", true);
    s["exl3i"]["scale"]       = setting("2", "f.yaml:10", "models.m.plugin-options.exl3i.scale", true);
    s["exl3i"]["enabled"]     = setting("false", "f.yaml:11", "models.m.plugin-options.exl3i.enabled", true);

    ResolvedPluginOptions r;
    REQUIRE_OK(resolve_plugin_options(declared(), s, &r));
    const std::vector<ResolvedOption>* o = r.of("exl3i");
    REQUIRE(o != nullptr);
    REQUIRE_EQ(o->size(), (size_t)5);
    CHECK_EQ((*o)[0].text, "on");           /* server-wide */
    CHECK(!(*o)[0].per_model);
    CHECK((*o)[0].set);
    CHECK_EQ((*o)[1].value.i, 0);           /* the model's */
    CHECK((*o)[1].per_model);
    CHECK_EQ((*o)[2].value.i, 8);
    CHECK_NEAR((*o)[3].value.f, 2.0, 1e-12);
    CHECK_EQ((*o)[4].text, "plain");        /* the plugin's default */
    CHECK(!(*o)[4].set);
    CHECK_EQ((*o)[4].source, "default");
    CHECK_EQ((*o)[2].source, "f.yaml:9 (models.m.plugin-options.exl3i.block-rows)");
    /* A plugin that declares none is not in the set. */
    CHECK(r.of("quiet") == nullptr);

    /* Typed as RadParams, plain keys: what RadModelMeta::options is. */
    const Geometry* g = r.params("exl3i");
    REQUIRE(g != nullptr);
    CHECK_EQ(g->n_params(), 5);
    CHECK_EQ(rad_param_geti(g->params(), g->n_params(), "block-rows", -1), 8);
    CHECK_EQ(rad_param_geti(g->params(), g->n_params(), "enabled", -1), 0);
    CHECK_NEAR(rad_param_getf(g->params(), g->n_params(), "scale", -1), 2.0, 1e-12);
    CHECK_EQ(std::string(rad_param_gets(g->params(), g->n_params(), "int8-verify", "")), "on");

    /* The kernel form: prefixed, added beside what is there. */
    Geometry k;
    k.set_i("M", 4);
    r.add_to("exl3i", &k);
    CHECK_EQ(k.n_params(), 6);
    long long n = 0;
    CHECK(k.get_i("option.block-rows", &n));
    CHECK_EQ(n, 8);
    CHECK_EQ(std::string(k.get_s("option.label")), "plain");

    const std::vector<std::string> lines = describe_plugin_options(r);
    REQUIRE_EQ(lines.size(), (size_t)1);
    CHECK_EQ(lines[0], "exl3i: int8-verify=on (server-wide), enabled=false (model), block-rows=8 "
                       "(model), scale=2 (model), label=plain (default)");
}

TEST(resolution_with_no_settings_is_every_default) {
    ResolvedPluginOptions r;
    REQUIRE_OK(resolve_plugin_options(declared(), {}, &r));
    const std::vector<ResolvedOption>* o = r.of("exl3i");
    REQUIRE(o != nullptr);
    for (const ResolvedOption& x : *o) CHECK(!x.set);
    CHECK_EQ((*o)[0].text, "auto");
    CHECK_EQ((*o)[1].value.i, 1);
    CHECK_EQ((*o)[2].value.i, 64);
}

TEST(resolution_refuses_an_unknown_plugin_key_or_bad_value_naming_the_setting) {
    auto refuse = [](const char* plugin, const char* key, const char* value) {
        PluginOptionSettings s;
        s[plugin][key] = setting(value, "f.yaml:7", (std::string("plugin-options.") + plugin + "." + key).c_str(),
                                 false);
        ResolvedPluginOptions r;
        int st = RAD_OK;
        std::string err = stderr_of([&] { st = resolve_plugin_options(declared(), s, &r); });
        CHECK_EQ(st, RAD_E_INVAL);
        CHECK(r.all().empty());
        return err;
    };
    std::string e = refuse("exl3x", "int8-verify", "on");
    CHECK(e.find("f.yaml:7: plugin-options.exl3x: 'exl3x' is not a plugin that declares options "
                 "(did you mean exl3i?); those that do: exl3i") != std::string::npos);
    e = refuse("exl3i", "int8-verfy", "on");
    CHECK(e.find("f.yaml:7: plugin-options.exl3i.int8-verfy is not an option of plugin 'exl3i' "
                 "(did you mean int8-verify?); it declares: int8-verify, enabled, block-rows, scale, "
                 "label") != std::string::npos);
    e = refuse("exl3i", "int8-verify", "maybe");
    CHECK(e.find("f.yaml:7: plugin-options.exl3i.int8-verify takes auto, on, off, not 'maybe'") !=
          std::string::npos);
    e = refuse("exl3i", "block-rows", "many");
    CHECK(e.find("takes a whole number, not 'many'") != std::string::npos);
    e = refuse("exl3i", "enabled", "yes");
    CHECK(e.find("takes true or false, not 'yes'") != std::string::npos);
    /* A plugin that declares nothing is not one options can be set on. */
    e = refuse("quiet", "x", "1");
    CHECK(e.find("'quiet' is not a plugin that declares options") != std::string::npos);
}

/* ------------------------------------------------------------------ delivered */

namespace {

/* What the first kernel instance of op t_opt saw, "key=value;..." */
std::string instance_saw(Registry& r) {
    Geometry g;
    std::vector<Band> b = r.build_bands("t_opt", "", 0, 0, g);
    if (b.size() != 1) return "<bands: " + std::to_string(b.size()) + ">";
    if (r.init_instance(b[0].dom[RAD_DOMAIN_DEVICE], 0, 1) != RAD_OK) return "<init failed>";
    const Plugin* p = r.plugin("radtest_opts");
    auto saw = reinterpret_cast<const char* (*)(void*)>(dlsym(p->handle, "radtest_opts_seen"));
    const std::string s = saw ? saw(b[0].dom[RAD_DOMAIN_DEVICE].instance) : "<no hook>";
    r.fini_instances();
    return s;
}

std::shared_ptr<const ResolvedPluginOptions> resolved_for(const Registry& r,
                                                          const PluginOptionSettings& s) {
    std::vector<PluginOptionSchema> d;
    for (const Plugin& p : r.plugins()) d.push_back({ p.name, p.options });
    auto o = std::make_shared<ResolvedPluginOptions>();
    CHECK_OK(resolve_plugin_options(d, s, o.get()));
    return o;
}

}  // namespace

TEST(a_kernels_init_gets_its_declared_defaults_when_nothing_sets_them) {
    Registry r;
    REQUIRE_OK(r.load_dir(opts_dir(), {}));
    CHECK_EQ(instance_saw(r), "verify=auto;enabled=1;block-rows=64;scale=0.5;label=plain");
}

TEST(a_kernels_init_gets_each_engines_own_resolved_options) {
    Registry r;
    REQUIRE_OK(r.load_dir(opts_dir(), {}));
    /* Two engines of one process share the loaded plugin and differ in what they were configured
     * with (registry.h, Sharing). */
    std::unique_ptr<Registry> a = r.share();
    std::unique_ptr<Registry> b = r.share();
    PluginOptionSettings sa, sb;
    sa["radtest_opts"]["verify"] = setting("on", "f.yaml:3", "models.a.plugin-options.radtest_opts.verify", true);
    sa["radtest_opts"]["label"]  = setting("alpha", "f.yaml:4", "models.a.plugin-options.radtest_opts.label", true);
    sb["radtest_opts"]["verify"] = setting("off", "f.yaml:8", "models.b.plugin-options.radtest_opts.verify", true);
    sb["radtest_opts"]["scale"]  = setting("0.25", "f.yaml:9", "models.b.plugin-options.radtest_opts.scale", true);
    a->set_plugin_options(resolved_for(*a, sa));
    b->set_plugin_options(resolved_for(*b, sb));
    CHECK_EQ(instance_saw(*a), "verify=on;enabled=1;block-rows=64;scale=0.5;label=alpha");
    CHECK_EQ(instance_saw(*b), "verify=off;enabled=1;block-rows=64;scale=0.25;label=plain");
    /* A third engine that sets nothing is unaffected by either. */
    std::unique_ptr<Registry> c = r.share();
    CHECK_EQ(instance_saw(*c), "verify=auto;enabled=1;block-rows=64;scale=0.5;label=plain");
}

TEST(an_architecture_plugins_probe_reads_its_options_from_the_meta) {
    Registry r;
    REQUIRE_OK(r.load_dir(archopts_dir(), {}));
    const Plugin* p = r.plugin("radtest_opts_arch");
    REQUIRE(p != nullptr);
    REQUIRE(p->arch_probe != nullptr);
    auto saw = reinterpret_cast<const char* (*)(void)>(dlsym(p->handle, "radtest_opts_arch_seen"));
    REQUIRE(saw != nullptr);

    PluginOptionSettings s;
    s["radtest_opts_arch"]["mode"] = setting("exact", "f.yaml:5", "models.m.plugin-options.radtest_opts_arch.mode", true);
    auto o = resolved_for(r, s);
    const Geometry* own = o->params("radtest_opts_arch");
    REQUIRE(own != nullptr);
    RadModelMeta meta{};
    meta.options = own->params();
    meta.n_options = own->n_params();
    RadArchProbe probe{};
    CHECK_OK(p->arch_probe(&meta, &probe));
    CHECK_EQ(std::string(saw()), "mode=exact;depth=3");

    /* A meta nobody resolved options for reads as an absent list. */
    RadModelMeta bare{};
    CHECK_OK(p->arch_probe(&bare, &probe));
    CHECK_EQ(std::string(saw()), "");
}

/* ------------------------------------------------------------------ the file against the plugins */

namespace {

/* A $RADIANCE_HOME holding links to the option plugins, so the engine's own directory layout
 * (kernels/, architectures/) is what the check reads. */
struct TempHome {
    fs::path root;
    TempHome() {
        root = fs::temp_directory_path() / ("radopt-" + std::to_string((long long)getpid()));
        fs::remove_all(root);
        fs::create_directories(root / "kernels");
        fs::create_directories(root / "architectures");
        fs::create_symlink(fs::absolute(opts_dir() + "/radtest_opts.so"),
                           root / "kernels" / "radtest_opts.so");
        fs::create_symlink(fs::absolute(archopts_dir() + "/radtest_opts_arch.so"),
                           root / "architectures" / "radtest_opts_arch.so");
    }
    ~TempHome() { std::error_code ec; fs::remove_all(root, ec); }
};

}  // namespace

TEST(the_file_is_checked_against_the_plugins_it_names_before_anything_loads) {
    TempHome h;
    const std::string head = "server:\n  radiance-home: " + h.root.string() + "\n";
    const std::string body = "models:\n  m:\n    model: /m/m.rad\n";
    fleet::FleetConfig fc;

    /* Every kind of plugin takes options. */
    REQUIRE_OK(yload(head + "plugin-options:\n  radtest_opts: {verify: \"on\"}\n"
                     "  radtest_opts_arch: {depth: 5}\n" + body, &fc));
    CHECK_OK(fleet::check_plugin_options(fc, false));
    std::string printed = stderr_of([&] { CHECK_OK(fleet::check_plugin_options(fc, true)); });
    CHECK(printed.find("model m plugin options: radtest_opts: verify=on (server-wide), enabled=true "
                       "(default)") != std::string::npos);
    CHECK(printed.find("radtest_opts_arch: mode=fast (default), depth=5 (server-wide)") !=
          std::string::npos);

    /* A model's own value is the one printed. */
    fleet::FleetConfig own;
    REQUIRE_OK(yload(head + "plugin-options:\n  radtest_opts: {verify: \"on\"}\n" +
                     body + "    plugin-options: {radtest_opts: {verify: \"off\"}}\n", &own));
    printed = stderr_of([&] { CHECK_OK(fleet::check_plugin_options(own, true)); });
    CHECK(printed.find("verify=off (model)") != std::string::npos);

    /* A misspelt key is a config error naming the line. */
    fleet::FleetConfig bad;
    REQUIRE_OK(yload(head + "plugin-options:\n  radtest_opts:\n    verfy: \"on\"\n" + body, &bad));
    int st = RAD_OK;
    const std::string err = stderr_of([&] { st = fleet::check_plugin_options(bad, false); });
    CHECK_EQ(st, RAD_E_INVAL);
    CHECK(err.find("fleet.yaml:5: plugin-options.radtest_opts.verfy is not an option of plugin "
                   "'radtest_opts' (did you mean verify?)") != std::string::npos);

    /* A bad value in a model, an unknown plugin. */
    fleet::FleetConfig badv;
    REQUIRE_OK(yload(head + body + "    plugin-options: {radtest_opts: {block-rows: lots}}\n", &badv));
    st = RAD_OK;
    CHECK(stderr_of([&] { st = fleet::check_plugin_options(badv, false); })
              .find("models.m.plugin-options.radtest_opts.block-rows takes a whole number") !=
          std::string::npos);
    CHECK_EQ(st, RAD_E_INVAL);
    fleet::FleetConfig unk;
    REQUIRE_OK(yload(head + "plugin-options: {nosuch: {a: 1}}\n" + body, &unk));
    st = RAD_OK;
    CHECK(stderr_of([&] { st = fleet::check_plugin_options(unk, false); })
              .find("'nosuch' is not a plugin that declares options") != std::string::npos);
    CHECK_EQ(st, RAD_E_INVAL);
}

TEST(a_file_that_sets_no_plugin_option_reads_no_plugin) {
    fleet::FleetConfig fc;
    REQUIRE_OK(yload("server:\n  radiance-home: /nonexistent/home\nmodels:\n  m:\n    model: /m/m.rad\n", &fc));
    CHECK_OK(fleet::check_plugin_options(fc, true));
    /* With an option set the missing directory is the error, named. */
    fleet::FleetConfig set;
    REQUIRE_OK(yload("server:\n  radiance-home: /nonexistent/home\nplugin-options: {p: {a: 1}}\n"
                     "models:\n  m:\n    model: /m/m.rad\n", &set));
    int st = RAD_OK;
    const std::string err = stderr_of([&] { st = fleet::check_plugin_options(set, false); });
    CHECK_EQ(st, RAD_E_INVAL);
    CHECK(err.find("/nonexistent/home") != std::string::npos);
}

TEST(a_reload_sees_changed_values_but_not_moved_lines) {
    PluginOptionSettings a, b;
    a["p"]["k"] = setting("1", "f.yaml:3", "plugin-options.p.k", false);
    b["p"]["k"] = setting("1", "f.yaml:30", "plugin-options.p.k", false);
    CHECK(same_option_values(a, b));
    b["p"]["k"].value = "2";
    CHECK(!same_option_values(a, b));
    b["p"]["k"].value = "1";
    b["p"]["j"] = setting("1", "f.yaml:31", "plugin-options.p.j", false);
    CHECK(!same_option_values(a, b));
    CHECK(!same_option_values(a, PluginOptionSettings{}));
    CHECK(same_option_values(PluginOptionSettings{}, PluginOptionSettings{}));
}

RAD_TEST_MAIN()
