"""Specialize the upstream PXB one-shot protocol for exactly eight BF16 rows."""

import hashlib
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_bytes()
assert (
    hashlib.sha256(src).hexdigest()
    == "26c212d99446d696a5bc574a634bdfa7bdc3d168a92d88c346417b973be88f74"
)
s = src.decode()
a = s.index("__global__ __launch_bounds__(512, 1) void shm_v5_allreduce_kernel(")
b = s.index("    if (can_pxb && pxb_bfp == 1", a)
c = s.index("    // Hybrid CX8-partner P2P + pair Host-SHM 1-Shot", b)
body = s[a:c]
body = body.replace(
    "__global__ __launch_bounds__(512, 1) void shm_v5_allreduce_kernel(",
    "template<int G> __global__ void arhc(",
)
body = body.replace(
    "    uint4* __restrict__ output_vec,",
    """    uint4* __restrict__ hyper, const __nv_bfloat16* __restrict__ inj,
    const uint4* __restrict__ weights, uint4* __restrict__ norm, float eps,""",
)
body = body.replace(
    "    const int b_local",
    "    __shared__ uint4 stage[256];\n    const int b_local",
    1,
)
body = body.replace("output_vec[p << 1]", "stage[(p << 1)-fb]").replace(
    "output_vec[(p << 1) + 1]", "stage[(p << 1) + 1-fb]"
)
end = body.rindex("        return;")
body = (
    body[:end]
    + "        Pack128Bf16 out{stage[threadIdx.x]};\n"
    + Path("epilogue.cuh").read_text()
    + body[end:]
)
assert "output_vec" not in body and "hc_norm" in body
mode = sys.argv[2] if len(sys.argv) > 2 else "static"
assert mode in ("original", "static", "early")
if mode != "original":
    body = body.replace(
        "const int num_pairs = world_size >> 1;", "constexpr int num_pairs = 4;"
    )
    body = body.replace(
        "const int q = (pair_id + k) & pair_mask, src_r", "const int q = k, src_r"
    )
    body = body.replace(
        "for (int k = 0; k < num_pairs; ++k)",
        "#pragma unroll\n            for (int k = 0; k < num_pairs; ++k)",
    )
    body = body.replace(
        "for (int q = 0; q < num_pairs; ++q)",
        "#pragma unroll\n            for (int q = 0; q < num_pairs; ++q)",
    )
if mode == "early":
    body = body.replace(
        "        uint4* pt_in =",
        """        uint4 hh[4], ww[4];
        #pragma unroll
        for (int r=0;r<4;r++) {
            hh[r]=hyper[(blockIdx.x*4+r)*256+tid];
            ww[r]=weights[r*256+tid];
        }
        uint4* pt_in =""",
    )
    body = body.replace("h.u4=hyper[offset];", "h.u4=hh[br];").replace(
        "w[k].u4=weights[br*256+t];", "w[k].u4=ww[br];"
    )
footer = """
}
} // namespace
extern "C" int launch(int g, const uint4* input, uint4* hyper, const __nv_bfloat16* inj,
   const uint4* weight, uint4* norm, uint64_t* control, char** peers, char* mine, char* partner,
   int64_t stride, int64_t pstride, int rank, float eps, cudaStream_t stream) {
#define RUN(N) arhc<N><<<8,256,0,stream>>>(input,hyper,inj,weight,norm,eps,control,peers,mine,partner,stride,pstride,2048,rank,8,4096,2048,0,1,nullptr)
    switch(g){case 1: RUN(1);break;case 2: RUN(2);break;case 4: RUN(4);break;default:return -1;}
    return cudaGetLastError();
}
"""
Path("generated.cu").write_text(s[:a] + body + footer)
