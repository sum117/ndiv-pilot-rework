#include <math.h>
/* Depth-tested triangles. P: n x 3 x (x, y, towards the viewer). Writes triangle number and barycentric weights per pixel. */
void draw(int w,int h,long n,const float*P,int*I,float*B,float*Z){
  for(long t=0;t<n;t++){const float*a=P+9*t,*b=a+3,*c=a+6; float D=(b[0]-a[0])*(c[1]-a[1])-(c[0]-a[0])*(b[1]-a[1]); if(fabsf(D)<1e-9f)continue;
    int x0=(int)floorf(fminf(a[0],fminf(b[0],c[0]))-.5f),x1=(int)ceilf(fmaxf(a[0],fmaxf(b[0],c[0]))+.5f),y0=(int)floorf(fminf(a[1],fminf(b[1],c[1]))-.5f),y1=(int)ceilf(fmaxf(a[1],fmaxf(b[1],c[1]))+.5f);
    if(x0<0)x0=0; if(y0<0)y0=0; if(x1>w-1)x1=w-1; if(y1>h-1)y1=h-1;
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){float X=x+.5f-a[0],Y=y+.5f-a[1],v=(X*(c[1]-a[1])-(c[0]-a[0])*Y)/D,u=((b[0]-a[0])*Y-X*(b[1]-a[1]))/D,s=1-u-v; if(s<-1e-4f||u<-1e-4f||v<-1e-4f)continue;
      float z=s*a[2]+v*b[2]+u*c[2]; long k=(long)y*w+x; if(z>Z[k]){Z[k]=z;I[k]=(int)t;B[3*k]=s;B[3*k+1]=v;B[3*k+2]=u;}}}}
