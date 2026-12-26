// Forward-only triangle z-buffer. Atomic depth and face ID form one record.
// u,v,z are measured at integer pixel centres. No back-face culling.
#include <cuda_runtime.h>
#include <cmath>
using word = unsigned long long;

__global__ void raster(const float3 *__restrict__ X, const int3 *__restrict__ faces,
                       word *buf, int n, int nf, int s) {
  int f = blockIdx.x * blockDim.x + threadIdx.x;
  int view = blockIdx.y;
  if (f >= nf) return;
  int3 tri=faces[f];
  if ((unsigned)tri.x>=n || (unsigned)tri.y>=n || (unsigned)tri.z>=n) return;
  X += (long long)view*n;
  float3 a=X[tri.x], b=X[tri.y], c=X[tri.z];
  if (!(a.z > 1e-5f && b.z > 1e-5f && c.z > 1e-5f)) return;
  float x0=fminf(a.x,fminf(b.x,c.x)), x1=fmaxf(a.x,fmaxf(b.x,c.x));
  float y0=fminf(a.y,fminf(b.y,c.y)), y1=fmaxf(a.y,fmaxf(b.y,c.y));
  if (x0>s-1 || x1<0 || y0>s-1 || y1<0) return;
  float bx=b.x-a.x, by=b.y-a.y, cx=c.x-a.x, cy=c.y-a.y;
  float det=bx*cy-cx*by;
  if (!(fabsf(det)>1e-10f && isfinite(det))) return;
  float inv=1.f/det;
  int l=__float2int_ru(fmaxf(0,x0)), r=__float2int_rd(fminf(s-1,x1));
  int t=__float2int_ru(fmaxf(0,y0)), d=__float2int_rd(fminf(s-1,y1));
  buf += (long long)view*s*s;
  for (int y=t;y<=d;++y) {
    for (int x=l;x<=r;++x) {
      float p=((x-a.x)*cy-(y-a.y)*cx)*inv;
      float q=((y-a.y)*bx-(x-a.x)*by)*inv;
      float h=1-p-q;
      if (p>=-2e-6f && q>=-2e-6f && h>=-2e-6f) {
        float z=1.f/(h/a.z+p/b.z+q/c.z);
        if (z>0 && isfinite(z))
          atomicMin(buf+y*s+x,(word(__float_as_uint(z))<<32) | unsigned(f));
      }
    }
  }
}

extern "C" int render_mesh(const float3 *X, const int3 *faces, word *buf, int n,
                          int nf, int views, int s, cudaStream_t stream) {
  raster<<<dim3((nf+127)/128,views),128,0,stream>>>(X,faces,buf,n,nf,s);
  return int(cudaGetLastError());
}
