/* hyv3.cpp -- Tencent Hy-Memory HYV3 (BF16, FP8, and GGUF sources in one multi-claim plugin). */
#define FLINT_MODE 0
#define FLINT_NS   hyv3
#include "../flint/flint_hyv3_body.h"
#undef FLINT_MODE
#undef FLINT_NS

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(hyv3)
static const char* const kHyv3ToolTriggers[] = { "<tool_calls>" };
static const RadChatFormat kHyv3ChatFormat = {
    .struct_size = sizeof(RadChatFormat),
    .name = "hyv3",
    .reasoning_open = "<think>",
    .reasoning_close = "</think>",
    .reasoning_breaks = kHyv3ToolTriggers,
    .n_reasoning_breaks = 1,
    .reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT,
    .section_open = "<tool_calls>",
    .section_close = "</tool_calls>",
    .name_prefix = "<tool_call>",
    .name_suffix = "<tool_sep>",
    .call_end = "</tool_call>",
    .arg_prefix = "<arg_key>",
    .arg_name_suffix = "</arg_key>\n",
    .arg_value_prefix = "<arg_value>",
    .arg_value_suffix = "</arg_value>",
    .string_value = RAD_CHAT_VALUE_RAW,
    .other_value = RAD_CHAT_VALUE_JSON,
    .triggers = kHyv3ToolTriggers,
    .n_triggers = 1,
    .args_form = RAD_CHAT_ARGS_TAGGED,
};
namespace hyv3 {
inline const RadChatFormat* chat_format(const RadModelMeta*) { return &kHyv3ChatFormat; }
}
RAD_ARCH_CHAT_FORMAT(hyv3)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN_CLAIMS(hyv3, "0.2.0",
                       "Tencent Hy-Memory HYV3: Q/K-normalized full attention and sigmoid MoE",
                       { "hyv3", "",              0,                         0 },
                       { "hyv3", "fp8",           0,                         0 },
                       { "hyv3", "gguf_ftype_15", RAD_ARCH_CLAIM_NO_IMPORTS, 0 })
#endif
