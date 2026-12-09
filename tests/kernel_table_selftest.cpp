/* kernel_table_selftest.cpp -- Fast host-only table, constraint, tunable, and schema-parity
 * audit over EVERY built kernel plugin (.so): libgeneric (57 .hip units), libr2d, libv20,
 * libcdna, libr3d, libhalo, libr4d, spechub, glm, libavx, libref.
 *
 * Catches broken constraint keys, invalid tunable defaults, missing launches/fini hooks,
 * duplicate row names, and schema drift against libref in milliseconds without needing a GPU. */
#include "rad_abi.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

struct PluginView {
    std::string path;
    void* handle = nullptr;
    int (*count)() = nullptr;
    const RadKernelInfo* (*at)(int) = nullptr;
    int (*scount)() = nullptr;
    const RadOpSchema* (*sat)(int) = nullptr;

    bool open(const std::string& p) {
        path = p;
        handle = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "FAIL %s: dlopen(RTLD_NOW) failed: %s\n", p.c_str(), dlerror());
            return false;
        }
        count  = (int (*)())dlsym(handle, "rad_kernel_count");
        at     = (const RadKernelInfo* (*)(int))dlsym(handle, "rad_kernel_at");
        scount = (int (*)())dlsym(handle, "rad_kernel_schema_count");
        sat    = (const RadOpSchema* (*)(int))dlsym(handle, "rad_kernel_schema_at");
        if (!count || !at || !scount || !sat) {
            std::fprintf(stderr, "FAIL %s: missing kernel plugin entrypoints\n", p.c_str());
            dlclose(handle);
            handle = nullptr;
            return false;
        }
        return true;
    }

    ~PluginView() { if (handle) dlclose(handle); }

    const RadOpSchema* find_schema(const char* op) const {
        if (!op) return nullptr;
        const int n = scount();
        for (int i = 0; i < n; ++i) {
            const RadOpSchema* s = sat(i);
            if (s && s->op && !std::strcmp(s->op, op)) return s;
        }
        return nullptr;
    }
};

const RadParamSpec* find_param(const RadOpSchema* s, const char* key) {
    if (!s || !key) return nullptr;
    for (int i = 0; i < s->n_params; ++i)
        if (s->params[i].key && !std::strcmp(s->params[i].key, key)) return &s->params[i];
    return nullptr;
}

int audit_plugin(const PluginView& pv, const PluginView* ref) {
    int fails = 0;
    auto fail = [&](const std::string& msg) {
        std::fprintf(stderr, "FAIL %s: %s\n", pv.path.c_str(), msg.c_str());
        ++fails;
    };

    const int n_rows = pv.count();
    const int n_sch = pv.scount();
    if (n_rows <= 0) fail("declares 0 kernel rows");

    std::set<std::string> seen_names;
    for (int i = 0; i < n_rows; ++i) {
        const RadKernelInfo* k = pv.at(i);
        if (!k) { fail("row " + std::to_string(i) + " is null"); continue; }
        if (!k->name || !*k->name) fail("row " + std::to_string(i) + " has empty name");
        else if (!seen_names.insert(k->name).second)
            fail(std::string("duplicate row name '") + k->name + "'");
        const std::string rn = (k->name && *k->name) ? k->name : ("#" + std::to_string(i));
        if (!k->launch) fail("row '" + rn + "' has null launch");
        if (k->domain == RAD_DOMAIN_DEVICE && k->init && !k->fini)
            fail("row '" + rn + "' has device init without fini");
        if (!k->op || !*k->op) fail("row '" + rn + "' has empty op");

        const RadOpSchema* s = pv.find_schema(k->op);
        if (!s && ref) s = ref->find_schema(k->op);
        if (!s) {
            fail("row '" + rn + "' implements '" + (k->op ? k->op : "(null)") + "' with no schema");
        } else {
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& x = k->constraints[c];
                if (x.key && std::strncmp(x.key, "device.", 7) == 0) continue;
                const RadParamSpec* p = find_param(s, x.key);
                if (!p) {
                    fail("row '" + rn + "' constrains unknown param '" +
                         (x.key ? x.key : "(null)") + "' on op '" + k->op + "'");
                    continue;
                }
                if (x.op == RAD_C_IN) {
                    if (p->type == RAD_P_F64)
                        fail("row '" + rn + "' uses RAD_C_IN on float param '" + x.key + "'");
                    if (!x.sval || !*x.sval)
                        fail("row '" + rn + "' uses RAD_C_IN with empty set on '" + x.key + "'");
                }
                if (x.op == RAD_C_EQ && p->type == RAD_P_STR && !x.sval)
                    fail("row '" + rn + "' compares string param '" + x.key + "' to null");
                if (x.op == RAD_C_DIV && x.ival <= 0)
                    fail("row '" + rn + "' uses non-positive divisor on '" + x.key + "'");
            }
        }

        for (int t = 0; t < k->n_tunables; ++t) {
            const RadTunable& a = k->tunables[t];
            if (!a.key || a.n_values <= 0 || !a.values) {
                fail("row '" + rn + "' tunable axis " + std::to_string(t) + " is empty");
                continue;
            }
            bool has_default = false;
            std::set<int64_t> seen_vals;
            for (int v = 0; v < a.n_values; ++v) {
                if (!seen_vals.insert(a.values[v]).second)
                    fail("row '" + rn + "' tunable '" + a.key + "' has duplicate value");
                if (a.values[v] == a.deflt) has_default = true;
            }
            if (!has_default)
                fail("row '" + rn + "' tunable '" + a.key + "' default not in values");
            if (!a.doc || !*a.doc)
                fail("row '" + rn + "' tunable '" + a.key + "' missing doc");
        }
    }

    /* Cross-check every schema this plugin declares against libref's schema (if shared). */
    if (ref && ref != &pv) {
        for (int i = 0; i < n_sch; ++i) {
            const RadOpSchema* mine = pv.sat(i);
            if (!mine || !mine->op) continue;
            const RadOpSchema* theirs = ref->find_schema(mine->op);
            if (!theirs) continue;
            if (mine->n_params != theirs->n_params) {
                fail(std::string("op '") + mine->op + "' param count disagrees with libref");
                continue;
            }
            for (int q = 0; q < mine->n_params; ++q) {
                const RadParamSpec& x = mine->params[q];
                const RadParamSpec& y = theirs->params[q];
                if (!x.key || !y.key || std::strcmp(x.key, y.key) || x.type != y.type ||
                    x.required != y.required || x.role != y.role) {
                    fail(std::string("op '") + mine->op + "' param " + std::to_string(q) +
                         " disagrees with libref");
                    break;
                }
            }
            if (mine->n_operands != theirs->n_operands) {
                fail(std::string("op '") + mine->op + "' operand count disagrees with libref");
                continue;
            }
            for (int q = 0; q < mine->n_operands; ++q) {
                const RadOperandSpec& x = mine->operands[q];
                const RadOperandSpec& y = theirs->operands[q];
                if (x.role != y.role || x.optional != y.optional) {
                    fail(std::string("op '") + mine->op + "' operand " + std::to_string(q) +
                         " disagrees with libref");
                    break;
                }
            }
        }
    }
    return fails;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: kernel_table_selftest <plugin1.so> [plugin2.so ...]\n");
        return 2;
    }
    std::vector<PluginView> views((size_t)(argc - 1));
    int fails = 0;
    const PluginView* ref = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!views[(size_t)(i - 1)].open(argv[i])) {
            ++fails;
            continue;
        }
        const std::string p(argv[i]);
        if (p.size() >= 9 && p.compare(p.size() - 9, 9, "libref.so") == 0)
            ref = &views[(size_t)(i - 1)];
    }
    int checked = 0;
    for (const PluginView& pv : views) {
        if (!pv.handle) continue;
        fails += audit_plugin(pv, ref);
        ++checked;
    }
    if (checked == 0) return 77;
    if (fails == 0)
        std::printf("kernel_table_selftest: %d kernel plugin(s) passed table & schema invariants\n", checked);
    return fails ? 1 : 0;
}
