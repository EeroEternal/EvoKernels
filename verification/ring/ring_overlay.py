"""Build a throwaway, isolated-channel-only TP8 mode-3 benchmark."""

import hashlib
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
assert (
    hashlib.sha256(data).hexdigest()
    == "26c212d99446d696a5bc574a634bdfa7bdc3d168a92d88c346417b973be88f74"
)
s = data.decode()
a = s.index("__global__ __launch_bounds__(512, 1) void shm_v5_allreduce_kernel(")
b = s.index("    shm_v5_allreduce_kernel<<<", a)
c = s.index("    EVOKERNELS_CUDA_CHECK", b)
k = s[a:b]
i = k.index("const bool stable = pxb_bfp == 3;")
j = k.index("pdl_launch_dependents();", i)
j = k.index("if (tid < world_size)", j)
assert "65536 + (b * 8 + rank)" in k[j : j + 300]
k = k[:j] + k[j:].replace(
    "if (tid < world_size)", "if (!Implicit && tid < world_size)", 1
)
k = k.replace("if (step > ring_depth)", "if (!Implicit && step > ring_depth)", 1)
launch = s[b:c]
condition = """    if (std::getenv("W9_DEDICATED")) {
        if (pxb_bfp != 3 || world_size != 8 || launch_blocks != 8 || ar_cta_done_ptr ||
            !my_hbm_ptr || !pt_hbm_ptr || num_vecs > pxb_max_vecs ||
            num_vecs <= one_shot_max_vecs || num_vecs % 256 || num_vecs <= 20480) std::abort();
"""


def inst(which):
    return launch.replace("kernel<<<", "kernel<" + which + "><<<")


Path("ring.cu").write_text(
    "#include <cstdlib>\n"
    + s[:a]
    + "template<bool Implicit>\n"
    + k
    + condition
    + inst("true")
    + "    } else {\n"
    + inst("false")
    + "    }\n"
    + s[c:]
)
