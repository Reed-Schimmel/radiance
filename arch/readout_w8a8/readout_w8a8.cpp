/* readout_w8a8 -- 255-code decision readout models over the IQ8R Qwen3.5 trunk (/v1/systemone). */
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35_readout_w8a8
#define QWEN35_ARCH_ID "readout"
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include <arch/rad_block_readout.h>

#include <cstdio>

RAD_READOUT_QWEN35_BODY(readout_w8a8, qwen35_readout_w8a8, "readout_w8a8")

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(readout_w8a8)
RAD_ARCH_PLUGIN(readout_w8a8, "readout", "w8a8_fwht128", "0.1.0",
                "255-code decision readout models (GLiDE, PKU-KCL-Meteor, Adjudex, pplx-decider): "
                "the Qwen3.5 trunk of qwen35_w8a8, rotated int8 (IQ8R), its full attention over "
                "the whole prompt, for /v1/systemone")
