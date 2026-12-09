/* readout_bf16 -- 255-code decision readout models over the bf16 Qwen3.5 trunk (/v1/systemone). */
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_bf16/qwen35_bf16.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include <arch/rad_block_readout.h>

#include <cstdio>

RAD_READOUT_QWEN35_BODY(readout_bf16, qwen35_bf16, "readout_bf16")

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(readout_bf16)
RAD_ARCH_PLUGIN(readout_bf16, "readout", "", "0.1.0",
                "255-code decision readout models (GLiDE, PKU-KCL-Meteor, Adjudex, pplx-decider): "
                "the Qwen3.5 trunk of qwen35_bf16, bf16, its full attention over the whole "
                "prompt, for /v1/systemone")
