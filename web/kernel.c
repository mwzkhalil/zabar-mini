#include <wasm_simd128.h>
#define W 64
#define N 1136
#define VBYTES 180000
__attribute__((import_module("env"), import_name("exp"))) double hostexp(double);
static float weights[VBYTES];
static int input[N*3];
static float state[N][W], a[N][W], b[N][W], t[N][80], scores[N][16];
static float *reader;
static float *take(int n){float *p=reader;reader+=n;return p;}
unsigned wptr(void){return (unsigned)weights;}
unsigned iptr(void){return (unsigned)input;}
unsigned optr(void){return (unsigned)scores;}

static inline float gelu(float z){
    if(z>5.6f) return z;
    if(z< -5.6f)return 0.f;
    float h=__builtin_fabsf(z)*0.7071067811865475f;
    float r=1.f/(1.f+0.3275911f*h);
    float v=(((((1.061405429f*r-1.453152027f)*r+1.421413741f)*r-0.284496736f)*r+0.254829592f)*r)*(float)hostexp(-h*h);
    return 0.5f*z*(z<0.f?v:2.f-v);
}
static inline void mul(float *restrict dst,const float *restrict p,const float *restrict x, int k,int m){
    for (int i=0;i<k;i++) {
        v128_t y=wasm_f32x4_splat(x[i]);
        for(int q=0;q<m;q+=4){
            v128_t v=wasm_v128_load(dst+q);
            v128_t r=wasm_v128_load(p+i*m+q);
            wasm_v128_store(dst+q,wasm_f32x4_add(v,wasm_f32x4_mul(r,y)));
        }
    }
}
int forward(int n,int vocab){
    if(n>N||n<1)return -1;
    reader=weights;
    float *ch=take(vocab*48),*le=take(64),*ri=take(64);
    for(int i=0;i<n;i++){
        int *x=input+i*3;
        for(int q=0;q<48;q++)state[i][q]=ch[x[0]*48+q];
        for(int q=0;q<8;q++){
            state[i][48+q]=le[x[1]*8+q];state[i][56+q]=ri[x[2]*8+q];
        }
    }
    int rates[]={1,1,2,4,8,12};
    for(int layer=0;layer<6;layer++){
        float *sc=take(W),*bias=take(W),*k=take(W*W*5),*sc2=take(W),*bias2=take(W),*mat=take(W*W),*off=take(W);
        for(int i=0;i<n;i++)for(int q=0;q<W;q++){
            a[i][q]=state[i][q]*sc[q]+bias[q];b[i][q]=0;
        }
        for(int i=0;i<n;i++){
            for(int l=0;l<5;l++){
                int index=i+(l-2)*rates[layer];
                if(index>=0 && index<n)mul(b[i],k+l*W*W,a[index],W,W);
            }
            for(int q=0;q<W;q++){
                b[i][q]=gelu(b[i][q]*sc2[q]+bias2[q]);
                state[i][q]+=off[q];
            }
            mul(state[i],mat,b[i],W,W);
        }
    }
    float *sc=take(W),*bias=take(W),*m=take(W*80),*off=take(80),*m2=take(80*16),*off2=take(16);
    for(int i=0;i<n;i++){
        for(int q=0;q<W;q++)a[i][q]=state[i][q]*sc[q]+bias[q];
        for(int q=0;q<80;q++)t[i][q]=off[q];
        mul(t[i],m,a[i],W,80);
        for(int q=0;q<80;q++)t[i][q]=gelu(t[i][q]);
        for(int q=0;q<16;q++)scores[i][q]=off2[q];
        mul(scores[i],m2,t[i],80,16);
    }
    return reader-weights;
}
