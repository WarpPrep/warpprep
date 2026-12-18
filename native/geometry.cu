#include <cuda_runtime.h>
#include <math.h>
// Float32 device geometry. Voxel axes in xyz, memory layout BZYX.
template<int axis> __global__ void avg5(const float* __restrict__ a,float* __restrict__ b,int n,int D,int H,int W){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int s=axis==0?1:(axis==1?W:W*H);
 int m=axis==0?W:(axis==1?H:D);
 int j=(i/s)%m;
 if(j>=2 && j+2<m){
  b[i]=((a[i-2*s]+a[i-s])+a[i]+(a[i+s]+a[i+2*s]))*.2f;
 } else {
  float q=0.f;int k=0;
  #pragma unroll
  for(int u=-2;u<=2;u++)if(j+u>=0&&j+u<m){q+=a[i+u*s];k++;}
  b[i]=q/k;
 }
}
__device__ __forceinline__ float4 w4(float f){
 return make_float4(-.5f*f*(1-f)*(1-f),1+f*f*(-2.5f+1.5f*f),.5f*f+f*f*(2.f-1.5f*f),-.5f*f*f*(1.f-f));
}
__device__ __forceinline__ float row(const float *a,float4 w){
 return w.x*a[0]+w.y*a[1]+w.z*a[2]+w.w*a[3];
}
__device__ __forceinline__ float plane(const float *a,float4 x,float4 y,int W){
 return y.x*row(a,x)+y.y*row(a+W,x)+y.z*row(a+W*2,x)+y.w*row(a+W*3,x);
}
__device__ __noinline__ float border(const float *a,int X,int Y,int Z,int D,int H,int W,float4 x,float4 y,float4 z){
 float t=0,xx[]={x.x,x.y,x.z,x.w},yy[]={y.x,y.y,y.z,y.w},zz[]={z.x,z.y,z.z,z.w};
 for(int k=0;k<4;k++)for(int j=0;j<4;j++)for(int l=0;l<4;l++){
   int idx=(min(D-1,max(0,Z+k))*H+min(H-1,max(0,Y+j)))*W+min(W-1,max(0,X+l));
   t+=xx[l]*yy[j]*zz[k]*a[idx];
 }
 return t;
}
__device__ __forceinline__ float cubic(const float *a,float x,float y,float z,int D,int H,int W){
 int X=__float2int_rd(x),Y=__float2int_rd(y),Z=__float2int_rd(z);
 float4 u=w4(x-X),v=w4(y-Y),w=w4(z-Z);
 if(X<1||Y<1||Z<1||X>W-3||Y>H-3||Z>D-3)return border(a,X-1,Y-1,Z-1,D,H,W,u,v,w);
 a+=((Z-1)*H+Y-1)*W+X-1;
 int S=H*W;
 return w.x*plane(a,u,v,W)+w.y*plane(a+S,u,v,W)+w.z*plane(a+2*S,u,v,W)+w.w*plane(a+3*S,u,v,W);
}
__device__ __forceinline__ float sum32(float v){
 #pragma unroll
 for(int j=16;j;j/=2)v+=__shfl_down_sync(0xffffffff,v,j);
 return v;
}
template<int nt> __device__ __forceinline__ void reduce6(float *v){
 __shared__ float sh[6][nt/32];
 int t=threadIdx.x;
 #pragma unroll
 for(int j=0;j<6;j++){float u=sum32(v[j]);if(!(t&31))sh[j][t>>5]=u;}
 __syncthreads();
 if(t<32){
  #pragma unroll
  for(int j=0;j<6;j++)v[j]=sum32(t<nt/32?sh[j][t]:0.f);
 }
}
__device__ __forceinline__ float dot3(const float* r,float x,float y,float z){
 return r[0]*x+r[1]*y+r[2]*z+r[3];
}
constexpr int NT=128;
template<bool first> __global__ void project(const float* __restrict__ a,const float* __restrict__ c,const float* __restrict__ T,float* part,int m,int D,int H,int W){
 const int i=blockIdx.x*NT+threadIdx.x,b=blockIdx.y;
 float u[6]={};
 if(i<m){
  a+=b*D*H*W;c+=i;
  float x=c[0],y=c[m],z=c[2*m],val;
  if(first)val=a[(int(z)*H+int(y))*W+int(x)];
  else {
    T+=b*12;
    val=cubic(a,dot3(T,x,y,z),dot3(T+4,x,y,z),dot3(T+8,x,y,z),D,H,W);
  }
  float r=c[3*m]-val;
  #pragma unroll
  for(int j=0;j<6;j++)u[j]=r*c[(4+j)*m];
 }
 reduce6<NT>(u);
 if(!threadIdx.x){
  #pragma unroll
  for(int j=0;j<6;j++)part[(b*6+j)*gridDim.x+blockIdx.x]=u[j];
 }
}
__global__ void finish(const float *part,float* v,float* T,int blocks,int D,int H,int W,float sx,float sy,float sz,float budget,bool first){
 int b=blockIdx.x;v+=6*b;T+=12*b;
 float u[6]={};
 for(int i=threadIdx.x;i<blocks;i+=NT){
  #pragma unroll
  for(int j=0;j<6;j++)u[j]+=part[(b*6+j)*blocks+i];
 }
 reduce6<NT>(u);
 if(threadIdx.x)return;
 if(!first)for(int j=0;j<6;j++)u[j]+=v[j];
 float r=sqrtf(u[0]*u[0]+u[1]*u[1]+u[2]*u[2])+2.84f*sqrtf(u[3]*u[3]+u[4]*u[4]+u[5]*u[5]);
 for(int j=0;j<6;j++)v[j]=u[j]*budget/fmaxf(budget,r);
 float a=v[3]*.02f,d=v[4]*.02f,e=v[5]*.02f,t=sqrtf(a*a+d*d+e*e);
 float h=t<.0001f?1.f:sinf(t)/t,l=t<.0001f?1.f:sinf(.5f*t)/(.5f*t);l=.5f*l*l;
 float R[]={1-l*(d*d+e*e),l*a*d-h*e,l*a*e+h*d,l*d*a+h*e,1-l*(a*a+e*e),l*d*e-h*a,l*a*e-h*d,l*d*e+h*a,1-l*(a*a+d*d)};
 float s[]={sx,sy,sz},c[]={(W-1)*.5f,(H-1)*.5f,(D-1)*.5f};
 #pragma unroll
 for(int j=0;j<3;j++){
   float z=c[j]+v[j]/s[j];
   #pragma unroll
   for(int k=0;k<3;k++){float p=R[j*3+k]*s[k]/s[j];T[j*4+k]=p;z-=p*c[k];}
   T[j*4+3]=z;
 }
}
extern "C" int geo(const float *a,const float *lo,const float *hi,float *tmp,float *sm,float *v,float *T,float *part,
 int B,int D,int H,int W,int nlo,int nhi,int p,int q,float sx,float sy,float sz,float budget,cudaStream_t stream){
 int n=B*D*H*W,g=(n+255)/256;
 avg5<0><<<g,256,0,stream>>>(a,sm,n,D,H,W);
 avg5<1><<<g,256,0,stream>>>(sm,tmp,n,D,H,W);
 avg5<2><<<g,256,0,stream>>>(tmp,sm,n,D,H,W);
 for(int i=0;i<p+q;i++){
  int m=(i<p)?nlo:nhi;const float *img=i<p?sm:a,*cache=i<p?lo:hi;
  int blocks=(m+NT-1)/NT;dim3 grid(blocks,B);
  if(!i)project<true><<<grid,NT,0,stream>>>(img,cache,T,part,m,D,H,W);
  else project<false><<<grid,NT,0,stream>>>(img,cache,T,part,m,D,H,W);
  finish<<<B,NT,0,stream>>>(part,v,T,blocks,D,H,W,sx,sy,sz,budget,i==0);
 }
 return int(cudaGetLastError());
}
