#include "nano.h"
#include "student_weights.h"
#include <cmath>
#include <algorithm>
#include <cstdint>
namespace Nano {
struct KV { uint8_t bytes[D/2]; float scale; };
// Each entry = 48 packed INT4 bytes + 4-byte scale.
struct Workspace {
    KV k[L][T],v[L][T];
    float x[D],norm[D],qkv[3*D],attn[D],proj[D],ff[F],scores[T];
    int pos;
};
static Workspace w{};
static_assert(sizeof(KV)==52,"unexpected alignment");
static_assert(sizeof(Workspace)<116*1024,"workspace budget");
struct Layer { const float *n1,*n2; const uint8_t *qkv,*o,*up,*down; float sq,so,su,sd; };
#define LAYER(i) {SW::layers_##i##_n1_weight,SW::layers_##i##_n2_weight,SW::layers_##i##_qkv_weight,SW::layers_##i##_o_weight,SW::layers_##i##_up_weight,SW::layers_##i##_down_weight,SW::layers_##i##_qkv_weight_scale,SW::layers_##i##_o_weight_scale,SW::layers_##i##_up_weight_scale,SW::layers_##i##_down_weight_scale}
static const Layer layers[]={LAYER(0),LAYER(1),LAYER(2),LAYER(3)};
#undef LAYER
void reset(){w.pos=0;}
int position(){return w.pos;}
size_t workspace_bytes(){return sizeof(w);}
bool fixture(){return SW::fixture;}
const char* model_sha(){return SW::source_sha;}
static void rms(const float* x,const float* weight,float* out){
    float s=0;for(int i=0;i<D;i++)s+=x[i]*x[i];
    // PyTorch RMSNorm FP32 default eps.
    float a=1.0f/std::sqrt(s/D+1.1920928955078125e-7f);
    for(int i=0;i<D;i++)out[i]=x[i]*a*weight[i];
}
static void mat(const uint8_t* p,float scale,const float* x,float* y,int rows,int cols){
    for(int r=0;r<rows;r++){float sum=0;for(int c=0;c<cols;c+=4){
        unsigned b=*p++;for(int j=0;j<4;j++){unsigned q=(b>>(2*j))&3u;if(q==0)sum-=x[c+j];else if(q==2)sum+=x[c+j];}
    }y[r]=sum*scale;}
}
static void pack(const float* x,KV& dst){
    float m=0;for(int i=0;i<D;i++)m=std::max(m,std::fabs(x[i]));
    dst.scale=std::max(m/7.0f,1e-12f);
    for(int i=0;i<D;i+=2){
        int a=std::max(-7,std::min(7,(int)std::round(x[i]/dst.scale)));
        int b=std::max(-7,std::min(7,(int)std::round(x[i+1]/dst.scale)));
        dst.bytes[i/2]=(uint8_t)((a+7)|((b+7)<<4));
    }
}
static float get(const KV& a,int i){return (int((a.bytes[i/2]>>(4*(i&1)))&15u)-7)*a.scale;}
bool forward(uint16_t token,float* logits){
    if(!logits||token>=V||w.pos>=T)return false;
    const int pos=w.pos;
    for(int i=0;i<D;i++)w.x[i]=SW::emb_weight[token*D+i]+SW::pos_weight[pos*D+i];
    for(int l=0;l<L;l++){
        const auto& a=layers[l];rms(w.x,a.n1,w.norm);
        mat(a.qkv,a.sq,w.norm,w.qkv,3*D,D);
        pack(w.qkv+D,w.k[l][pos]);pack(w.qkv+2*D,w.v[l][pos]);
        for(int h=0;h<H;h++){
            int b=h*(D/H);float mx=-INFINITY;
            for(int t=0;t<=pos;t++){float s=0;for(int j=b;j<b+D/H;j++)s+=w.qkv[j]*get(w.k[l][t],j);w.scores[t]=s/std::sqrt(float(D/H));mx=std::max(mx,w.scores[t]);}
            float den=0;for(int t=0;t<=pos;t++){w.scores[t]=std::exp(w.scores[t]-mx);den+=w.scores[t];}
            for(int j=b;j<b+D/H;j++){float s=0;for(int t=0;t<=pos;t++)s+=w.scores[t]*get(w.v[l][t],j);w.attn[j]=s/den;}
        }
        mat(a.o,a.so,w.attn,w.proj,D,D);for(int i=0;i<D;i++)w.x[i]+=w.proj[i];
        rms(w.x,a.n2,w.norm);mat(a.up,a.su,w.norm,w.ff,F,D);
        for(int i=0;i<F;i++){float x=w.ff[i];w.ff[i]=.5f*x*(1+std::erf(x*.7071067811865475f));}
        mat(a.down,a.sd,w.ff,w.proj,D,F);for(int i=0;i<D;i++)w.x[i]+=w.proj[i];
    }
    rms(w.x,SW::norm_weight,w.norm);
    for(int i=0;i<V;i++){float s=0;for(int j=0;j<D;j++)s+=w.norm[j]*SW::emb_weight[i*D+j];if(!std::isfinite(s))return false;logits[i]=s;}
    ++w.pos;return true;
}
}
