            // One CTA spans exactly 256 packs. All threads reach every barrier.
            const int row=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
            __shared__ float sums[4][8];
            __shared__ float hc_norm[4];
            #pragma unroll
            for (int start=0; start<4; start+=G) {
                Pack128Bf16 packed[G], w[G];
                #pragma unroll
                for (int k=0;k<G;k++) {
                    const int br=start+k, offset=(row*4+br)*256+t;
                    Pack128Bf16 h;
                    h.u4=hyper[offset];
                    w[k].u4=weights[br*256+t];
                    float z=__bfloat162float(inj[row*4+br]);
                    float sig;
                    float den=1.f+exp2f((-0.25f*z)*1.4426950408889634f);
                    asm("rcp.approx.f32 %0, %1;" : "=f"(sig) : "f"(den));
                    float scale=__bfloat162float(__float2bfloat16_rn(sig+sig));
                    float x[8];
                    #pragma unroll
                    for (int j=0;j<8;j++) {
                        float v=__fmaf_rn(__bfloat162float(out.elems[j]),scale,__bfloat162float(h.elems[j]));
                        packed[k].elems[j]=__float2bfloat16_rn(v);
                        x[j]=__bfloat162float(packed[k].elems[j]);
                    }
                    hyper[offset]=packed[k].u4;
                    float pair[4];
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        int p=(j/2)*4+(j%2);
                        pair[j]=__fmaf_rn(x[p],x[p],__fmul_rn(x[p+2],x[p+2]));
                    }
                    float q=(pair[0]+pair[2])+(pair[1]+pair[3]);
                    #pragma unroll
                    for(int m=16;m;m>>=1) q+=__shfl_xor_sync(0xffffffff,q,m);
                    if(lane==0) sums[br][warp]=q;
                }
                __syncthreads();
                if(t<8*G) {
                    int br=start+t/8;
                    float q=sums[br][t%8];
                    #pragma unroll
                    for(int m=4;m;m>>=1) q+=__shfl_xor_sync(0xffffffffu>>(32-8*G),q,m,8);
                    if(t%8==0) {
                        float inv;
                        asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(__fmaf_rn(q,1.f/2048,eps)));
                        hc_norm[br]=inv;
                    }
                }
                __syncthreads();
                #pragma unroll
                for(int k=0;k<G;k++){
                    const int br=start+k;
                    Pack128Bf16 y;
                    #pragma unroll
                    for(int j=0;j<8;j++) {
                        float v=__bfloat162float(packed[k].elems[j])*hc_norm[br];
                        y.elems[j]=__float2bfloat16_rn(v*(1.f+__bfloat162float(w[k].elems[j])));
                    }
                    norm[(row*4+br)*256+t]=y.u4;
                }
            }
