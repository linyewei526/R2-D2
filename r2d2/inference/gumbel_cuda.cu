#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <curand_kernel.h>
#include <cstdint>

struct Winner {
  float score;
  int token;
};
__device__ __forceinline__ Winner best(Winner x, Winner y) {
  return x.score > y.score || (x.score == y.score && x.token < y.token) ? x : y;
}
__device__ __forceinline__ Winner warp_best(Winner x) {
  for (int d=16; d; d>>=1) {
    Winner y{__shfl_down_sync(0xffffffff,x.score,d),__shfl_down_sync(0xffffffff,x.token,d)};
    x=best(x,y);
  }
  return x;
}
template<class T>
__global__ void tiles(const T* logits,const uint64_t* key,const int* live,float* mx,int* ids,
                      int v,int nb,int tile,bool pad,int start,const bool* allowed) {
  int row=start+blockIdx.y;
  if ((pad && row>=*live) || (allowed && !allowed[row])) return;
  Winner x{-CUDART_INF_F,0};
  int base=blockIdx.x*tile;
  for(int j=4*threadIdx.x;j<tile && base+j<v;j+=blockDim.x*4) {
    int tok=base+j;
    curandStatePhilox4_32_10_t state;
    curand_init(*key, uint64_t(row)*v+tok, 0, &state);
    float4 u=curand_uniform4(&state);
    const float rnd[4]={u.x,u.y,u.z,u.w};
    #pragma unroll
    for (int c=0;c<4;c++) {
      const float noise=-0.6931471806f*log2f(-log2f(rnd[c]*(1.0f-0x1p-23f)));
      float score=float(logits[row*v+tok+c])+noise;
      x=best(x,Winner{score,tok+c});
    }
  }
  x=warp_best(x);
  __shared__ Winner warp[8];
  if((threadIdx.x&31)==0)warp[threadIdx.x>>5]=x;
  __syncthreads();
  if(threadIdx.x<32) {
    x=threadIdx.x<blockDim.x/32?warp[threadIdx.x]:Winner{-CUDART_INF_F,0};
    x=warp_best(x);
    if(!threadIdx.x){mx[row*nb+blockIdx.x]=x.score;ids[row*nb+blockIdx.x]=x.token;}
  }
}
extern "C" int sample_tiles(void* logits,const void* key,const void* live,void* mx,void* ids,
                            int rows,int v,int tile,int dtype,int pad,int start,const bool* allowed,void* stream) {
  int nb=(v+tile-1)/tile;
  if(start>=rows) return 0;
  dim3 grid(nb,rows-start);
  cudaStream_t st=reinterpret_cast<cudaStream_t>(stream);
  #define LAUNCH(T) tiles<T><<<grid,128,0,st>>>((const T*)logits,(const uint64_t*)key,(const int*)live,(float*)mx,(int*)ids,v,nb,tile,pad,start,allowed)
  if(dtype==0) { LAUNCH(float); }
  else if(dtype==1) { LAUNCH(__nv_bfloat16); }
  else { LAUNCH(__half); }
  return cudaPeekAtLastError();
}
