// Independent colour-edge residuals in calibrated cameras. Raster depth comes only from CAD triangles.
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <algorithm>
using namespace std;
using vec = array<double,3>;
static inline vec dot(const double* A,const vec &b) {
  vec r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[i]+=A[3*i+j]*b[j];return r;
}
static inline vec inv(const double* A,const vec &b) {
  vec r{};for(int i=0;i<3;i++)for(int j=0;j<3;j++)r[j]+=A[3*i+j]*b[i];return r;
}
static inline double sample(const uint8_t* gray,int w,double x,double y) {
  int u=int(x),v=int(y);double a=x-u,b=y-v;
  auto p=gray+v*w+u;
  return (1-b)*((1-a)*p[0]+a*p[1])+b*((1-a)*p[w]+a*p[w+1]);
}
extern "C" void fit(int h,int w,const uint8_t *gray, const double *K,const double *E, const double *R, const double *C, double D,
 const double *vert,int n,const int *faces,int m,double radius,double *out) {
  constexpr int S=144;
  if(C[2]<.54*D||!(D>0))return;
  const double fx=K[0],fy=K[4],ox=K[2],oy=K[5];
  const double step=max(0.24,1.37*max(fx,fy)*D/(S*C[2]));
  const double u0=fx*C[0]/C[2]+ox-.5*(S-1)*step,v0=fy*C[1]/C[2]+oy-.5*(S-1)*step;
  if(u0>w||v0>h||u0+step*S<0||v0+step*S<0)return;
  vector<vec> projected(n);
  for(int i=0;i<n;i++) {
    vec q=dot(R,{vert[3*i],vert[3*i+1],vert[3*i+2]});
    double z=q[2]+C[2];if(z<=1)return;
    projected[i]={(fx*(q[0]+C[0])/z+ox-u0)/step,(fy*(q[1]+C[1])/z+oy-v0)/step,z};
  }
  constexpr float inf=1.e10;
  float z[S*S];fill(z,z+S*S,inf);
  for(int f=0;f<m;f++) {
    auto a=projected[faces[3*f]], b=projected[faces[3*f+1]], c=projected[faces[3*f+2]];
    int x0=max(0,int(ceil(min(a[0],min(b[0],c[0]))))), x1=min(S-1,int(floor(max(a[0],max(b[0],c[0])))));
    int y0=max(0,int(ceil(min(a[1],min(b[1],c[1]))))), y1=min(S-1,int(floor(max(a[1],max(b[1],c[1])))));
    double dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],det=dx*ey-dy*ex;
    if(abs(det)<1.e-10||x0>x1||y0>y1)continue;
    dx/=det;dy/=det;ex/=det;ey/=det;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
      double i=(x-a[0])*ey-(y-a[1])*ex,j=dx*(y-a[1])-dy*(x-a[0]);
      if(i>=0&&j>=0&&i+j<=1)z[y*S+x]=min(z[y*S+x],float(a[2]+(b[2]-a[2])*i+(c[2]-a[2])*j));
    }
  }
  const double inc=clamp(step*.83*radius,.60,2.1);
  double sw=0,signal=0,mass=0;int pixels=0;
  for(int y=3;y<S-3;y++)for(int x=3;x<S-3;x++){
    int at=y*S+x;double depth=z[at];if(depth>=inf)continue;
    pixels++;
    double threshold=depth+.075*D;
    int dx=(z[at+1]>threshold)-(z[at-1]>threshold),dy=(z[at+S]>threshold)-(z[at-S]>threshold);
    if(dx==0&&dy==0)continue;
    double a=0,b=0;
    for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++)if(z[at+i+S*j]>threshold){a+=i;b+=j;}
    double length=hypot(a,b);if(length<3)continue;
    a/=length;b/=length;
    if(a*dx+b*dy<.37)continue;
    double u=u0+(x+.5*dx)*step,v=v0+(y+.5*dy)*step;
    if(u<10*inc+1||u>w-3-10*inc||v<10*inc+1||v>h-3-10*inc)continue;
    double l[19],g[17],strength[17];
    for(int j=-9;j<=9;j++)l[j+9]=sample(gray,w,u+a*inc*j,v+b*inc*j);
    double peak=0,near=0,outside=0;int k=0;
    for(int j=-8;j<=8;j++){
      double value=g[j+8]=abs(l[j+10]-l[j+8]);
      double p=strength[j+8]=max(0.,min(64.,value-4.))/(1+.0625*j*j);
      if(p>peak){k=j;peak=p;}
      near=max(near,(value/(value+19))*exp(-j*j*.24));
      if(abs(j)>4)outside=max(outside,value/(value+19));
    }
    double other=0,s1=0,s2=0;
    for(int j=-8;j<=8;j++){
      if(abs(j-k)<2){s1+=j*g[j+8];s2+=g[j+8];}
      if(abs(j-k)>2)other=max(other,strength[j+8]);
    }
    signal+=near-.60*outside;mass+=1;
    double wt=(peak-.82*other)/64.;
    if(wt<=.01||s2<=1)continue;
    double move=inc*s1/s2;
    vec ray={(u-ox)/fx,(v-oy)/fy,1};
    vec normal=inv(E,{a*fx/depth,b*fy/depth,(-a*(u-ox)-b*(v-oy))/depth});
    vec arm=inv(E,{ray[0]*depth-C[0],ray[1]*depth-C[1],depth-C[2]});
    double jac[7]={arm[1]*normal[2]-arm[2]*normal[1],arm[2]*normal[0]-arm[0]*normal[2],
                   arm[0]*normal[1]-arm[1]*normal[0],D*normal[0],D*normal[1],D*normal[2],move};
    wt/=1+(move/3.)*(move/3.);
    sw+=wt;
    for(int i=0;i<7;i++)for(int j=0;j<7;j++)out[i*7+j]+=wt*jac[i]*jac[j];
  }
  for(int i=0;i<49;i++)out[i]/=max(12.,sw);
  out[49]=signal/max(mass,62.);out[50]=mass;out[51]=sw;out[52]=pixels;
}
