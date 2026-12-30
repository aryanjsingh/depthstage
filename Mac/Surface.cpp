// Small, CPU-only z-buffer for the measured depth passes and turntables.
// Camera matrix has rows right, up, forward. World units are metres.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
struct Pixel {
    float x,y,z;
    float rgb[3];
};
static inline uint8_t u8(float f) {return (uint8_t)std::min(255.f,std::max(0.f,f+.5f));}
static inline float dot3(const float* a,float x,float y,float z) {return a[0]*x+a[1]*y+a[2]*z;}
extern "C" void surface_view(
    unsigned char *dst, float *Z, int w, int h,
    const float *xyz, const float *rgb, const float *norm, int n,
    const int32_t *tri, int nt,const float *cam,const float *eye, float fx, float fy, float cx, float cy,
    float light, float radius, float wire, float alpha, float cull)
{
    std::vector<Pixel> v(n);
    for(int j=0;j<n;++j){
        const int i=3*j;
        const float X=xyz[i]-eye[0],Y=xyz[i+1]-eye[1],D=xyz[i+2]-eye[2];
        Pixel &q=v[j];
        float z=dot3(cam+6,X,Y,D);
        q.z=z;
        if(z<.018f) continue;
        q.x=cx+fx*dot3(cam,X,Y,D)/z;
        q.y=cy-fy*dot3(cam+3,X,Y,D)/z;
        float exposure=1.f;
        if(light>0){
            float a=norm[i],b=norm[i+1],c=norm[i+2];
            float nx=dot3(cam,a,b,c),ny=dot3(cam+3,a,b,c),nz=-dot3(cam+6,a,b,c);
            if(nz<0) {nx=-nx;ny=-ny;nz=-nz;}
            float key=std::max(0.f,-.45f*nx+.64f*ny+.6236f*nz);
            float rim=std::max(0.f,.95f*nx+.16f*ny-.27f*nz);
            exposure=(1-light)+light*(.34f+.63f*key+.17f*nz+.45f*rim*rim);
        }
        q.rgb[0]=rgb[i]*exposure;q.rgb[1]=rgb[i+1]*exposure;q.rgb[2]=rgb[i+2]*exposure;
        if(radius>0 && q.x>-radius && q.y>-radius && q.x<w+radius && q.y<h+radius){
            const float rr=radius*radius;
            int l=std::max(0,(int)std::floor(q.x-radius)),r=std::min(w-1,(int)std::ceil(q.x+radius));
            int t=std::max(0,(int)std::floor(q.y-radius)),b=std::min(h-1,(int)std::ceil(q.y+radius));
            for(int y=t;y<=b;y++)for(int x=l;x<=r;x++){
                int p=y*w+x;
                float dx=x+.5f-q.x,dy=y+.5f-q.y,d2=dx*dx+dy*dy;
                if(d2>rr||Z[p]<=z)continue;
                Z[p]=z;
                const float f=std::min(1.f,(1.f-d2/rr)*2.8f)*alpha;
                for(int k=0;k<3;k++) dst[p*3+2-k]=u8(q.rgb[k]*f+(1-f)*dst[p*3+2-k]);
            }
        }
    }
    if(radius>0) return;
    for(int j=0;j<nt;j++){
        const int32_t* t=&tri[j*3];
        if(t[0]<0||t[1]<0||t[2]<0||t[0]>=n||t[1]>=n||t[2]>=n)continue;
        const Pixel &a=v[t[0]], &b=v[t[1]], &c=v[t[2]];
        if(a.z<.018f||b.z<.018f||c.z<.018f)continue;
        const int x0=std::max(0,(int)floorf(std::min(a.x,std::min(b.x,c.x))));
        const int x1=std::min(w-1,(int)ceilf(std::max(a.x,std::max(b.x,c.x))));
        const int y0=std::max(0,(int)floorf(std::min(a.y,std::min(b.y,c.y))));
        const int y1=std::min(h-1,(int)ceilf(std::max(a.y,std::max(b.y,c.y))));
        if(x0>x1 || y0>y1) continue;
        float bx=b.x-a.x,by=b.y-a.y,cx0=c.x-a.x,cy0=c.y-a.y;
        float ar=bx*cy0-by*cx0;
        if(fabsf(ar)<1.e-6f || (cull>0 && ar>=0))continue;
        float inv=1.f/ar;
        for(int y=y0;y<=y1;y++){
            float py=y+.5f-a.y;
            for(int x=x0;x<=x1;x++){
                float px=x+.5f-a.x;
                float wb=(px*cy0-py*cx0)*inv, wc=(py*bx-px*by)*inv, wa=1-wb-wc;
                if(wa<-.00001f||wb<-.00001f||wc<-.00001f)continue;
                int p=y*w+x;
                float zz=1.f/(wa/a.z+wb/b.z+wc/c.z);
                if(zz>=Z[p])continue;
                Z[p]=zz;
                float edge=wire>0?std::clamp(1.f-std::min({wa,wb,wc})/wire,0.f,1.f):0.f;
                wa*=zz/a.z;wb*=zz/b.z;wc*=zz/c.z;
                for(int k=0;k<3;k++){
                    float value=(wa*a.rgb[k]+wb*b.rgb[k]+wc*c.rgb[k])*(1-edge)+edge*242;
                    dst[p*3+2-k]=u8(value*alpha+(1-alpha)*dst[p*3+2-k]);
                }
            }
        }
    }
}
