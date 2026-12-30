#include <stdio.h>
#include <stdint.h>

// Keep the oracle scalar and separate. The forward-overlap cases must see
// the value stored by the earlier iteration, even inside a full vector.
void scaled(float *out,const float *x,const float *y,float a,int n) {
    for (int i=0;i<n;++i) out[i]=x[i]+a*y[i];
}
void quotients(double *x,const double *y,unsigned long n) {
    for (unsigned long i=0;i<n;++i) x[i]=x[i]/y[i];
}
void mix_words(uint32_t *dst,const uint32_t *a,const uint32_t *b,unsigned n) {
    for (unsigned i=0;i<n;++i) dst[i]=(a[i]^b[i])-b[i];
}
void blend_bytes(uint8_t *dst,const uint8_t *a,const uint8_t *b,unsigned n) {
    for (unsigned i=0;i<n;++i) dst[i]=(a[i]+b[i])^a[i];
}
void products(float *d,const float *x,const float *y) {
    float u=x[0]*y[0]-x[1]*y[1];
    float v=x[0]*y[1]+x[1]*y[0];
    d[0]=u; d[1]=v;
}
double combine(double a,double b,double c,double d) {
    return (a-b*c)/(d+c*a)+(b+d)/(a+c);
}
float differences(float x,float y,float z) {
    return (x-(y-z))*(z+(y-x));
}

// Modular accumulation and low products must be independent of the
// partition between the vector body and its scalar epilogue.
unsigned sum(const uint32_t *a,unsigned n) {
    unsigned s=17;
    for (unsigned i=0;i<n;i++) s+=a[i];
    return s;
}
unsigned sum8(const uint8_t *a,int n) {
    unsigned s=0;
    for (int i=0;i<n;i++) s+=a[i];
    return s;
}
uint32_t dotu(const unsigned *x,const unsigned *y,unsigned n) {
    uint32_t v=0;
    for (unsigned i=0;i<n;i++) v+=x[i]*y[i];
    return v;
}
unsigned dot16(const short *x,const short *y,unsigned n) {
    unsigned v=0;
    for (unsigned i=0;i<n;i++) v+=x[i]*y[i];
    return v;
}
unsigned xorr(const unsigned *x,int n) {
    unsigned v=123;
    for (int i=0;i<n;i++) v^=x[i];
    return v;
}
void scale16(short *d,const short *x,const short *y,unsigned n) {
    for (unsigned i=0;i<n;i++) d[i]=x[i]*y[i];
}
void plus_bias(unsigned *out,const unsigned *x,unsigned bias,int n) {
    for (int i=0;i<n;++i) out[i]=bias+x[i];
}
void scale_bias(uint32_t *d,const uint32_t *x,const uint32_t *y,unsigned c,int n) {
    for (int i=0;i<n;i++) d[i]=x[i]*y[i]+c;
}

typedef union { double f; uint64_t bits; } DoubleBits;
__attribute__((noinline)) double adjust(double x,double y) { return x*2-y; }
double live_across(double a,double b,int flag) {
    double u=a-b, v=adjust(a,b);
    return flag ? u+v : u-v;
}
uint64_t reinterpret(double v) { DoubleBits t; t.f=v; return t.bits; }

unsigned matches(const unsigned char *a,const unsigned char *b,unsigned n) {
    unsigned s=1;
    for(unsigned i=0;i<n;++i) s+=a[i]!=b[i];
    return s;
}
void stream_shift(uint32_t *dst,const uint32_t *src,unsigned n) {
    for(unsigned i=0;i<n;++i) *dst++=(*src++>>7)^0xab123456u;
}
void stream_float(float *dst,const float *src,int n) {
    for(int i=0;i<n;++i) *dst++=*src++*0.25f;
}
void shift64(uint64_t *dst,const uint64_t *src,long n) {
    for(long i=0;i<n;++i) dst[i]=(src[i]>>17)+(src[i]<<5);
}
void shift_signed(int *dst,const int *src,int n) {
    for(int i=0;i<n;++i) dst[i]=(src[i]>>13)-4;
}

uint32_t pack_parts(const unsigned char *x,unsigned n) {
    union { unsigned char part[4]; uint32_t word; } v;
    v.word=0xacbd3021u;
    unsigned total=0;
    for(unsigned i=0;i+3<n;i+=4){
        v.part[0]=x[i]; v.part[1]=x[i+1]; v.part[2]=x[i+2];
        if (x[i]&1) v.part[3]=x[i+3];
        total^=v.word; v.part[0]+=3; v.part[1]+=x[i]; v.part[2]+=v.part[3];
        total+=v.word;
    }
    return total;
}
void pair_chain(float *x,float *a,float *b) {
    x[0]=a[0]+b[0]; x[1]=a[1]+b[1];
    x[2]=x[0]-b[0]; x[3]=x[1]-b[1];
    x[0]=x[0]+x[2]; x[1]=x[1]+x[3];
}

int small_set(int v,unsigned other) {
    if(v==-20||v==33||v==-10||v==41||v==37||v==0||v==2||v==7||v==1) return other+5;
    return other-1;
}
uint32_t optional_word(const unsigned char *s,unsigned n,int fourth) {
    union { unsigned char v[4]; unsigned word; } u;
    u.word=0x69000271u;
    unsigned total=15;
    for(unsigned i=0;i<n;i+=fourth==4?4:3) {
        u.v[0]=s[i];u.v[1]=s[i+1];u.v[2]=s[i+2];
        if(fourth==4) u.v[3]=s[i+3];
        total=(total*23)^u.word;
    }
    return total;
}

unsigned sum_u16(const uint16_t *a,unsigned n) {unsigned s=7; for(unsigned i=0;i<n;i++)s+=a[i];return s;}
unsigned sum_s16(const int16_t *a,unsigned n) {unsigned s=3; for(unsigned i=0;i<n;i++)s+=a[i];return s;}
uint64_t sum_u32(const uint32_t *a,unsigned n) {uint64_t s=9; for(unsigned i=0;i<n;i++)s+=a[i];return s;}
uint64_t sum_s32(const int32_t *a,unsigned n) {uint64_t s=13; for(unsigned i=0;i<n;i++)s+=a[i];return s;}
void split_pair(float *d,const float *x,const float *y) {
    float u[2],v[2];
    u[0]=x[0]+y[0];u[1]=x[1]+y[1];
    v[0]=x[0]-y[0];v[1]=x[1]-y[1];
    d[0]=u[0]+v[1];d[1]=u[1]-v[0];
    d[2]=u[0]-v[1];d[3]=u[1]+v[0];
}
void rotate_pair(float *d,const float *x,const float *y) {
    float u[2],v[2];
    u[0]=x[0]*y[1]-x[1]*y[0];u[1]=x[0]*y[0]+x[1]*y[1];
    v[0]=x[0]*y[0];v[1]=x[1]*y[1];
    d[0]=u[0]-v[0];d[1]=u[1]+v[1];
    d[2]=u[0]+v[0];d[3]=u[1]-v[1];
}

static inline double weighted(double a,int m,float b,double c,float d,double e,double f,double g,double h) {
    double x=(a+b)*(c-d);
    double y=(e-f)*(g+h);
    return m ? x+y:x-y;
}
double mix_fp(double a,int flag) {
    return weighted(a,flag,0.5f,8,2.0f,7,5,4,1);
}
static inline float sqdiff(float a,float b) { float v=a-b; return v*v; }
void distances(float *o,const float *x,const float *y,unsigned n) {
    for (unsigned i=0;i<n;++i) o[i]=sqdiff(x[i],y[i]);
}

uint32_t emit_word(unsigned char *d,int start,unsigned word,int fields) {
    union { unsigned word; unsigned char b[4]; } u;
    u.word=word;
    d[start]=u.b[0]; d[start+1]=u.b[1]; d[start+2]=u.b[2];
    if (fields==4) d[start+3]=u.b[3];
    return u.word+fields;
}
uint32_t escape_word(unsigned word,int start) {
    union { unsigned word; unsigned char b[8]; } u;
    u.word=word;
    unsigned char *d=u.b+start;
    d[0]=u.b[0]; d[1]=u.b[1]; d[2]=u.b[2]; d[3]=u.b[3];
    return u.word;
}

void prefix_add(uint32_t *d,const uint32_t *x,unsigned n){for(unsigned i=1;i<n;++i)d[i]=x[i]+d[i-1];}
void prefix_or(uint64_t *d,const uint64_t *x,unsigned long n){for(unsigned long i=1;i<n;++i)d[i]=d[i-1]|x[i];}
void prefix_xor(unsigned *d,const unsigned *x,int n){for(int i=1;i<n;++i)d[i]=d[i-1]^x[i];}
void integral(float *d,const float *x,int n){for(int i=1;i<n;++i)d[i]=d[i-1]+x[i];}
long wide_dot(const int16_t *x,const int16_t *y,unsigned n){long v=31; for(unsigned i=0;i<n;i++)v+=x[i]*y[i];return v;}

typedef struct { uint8_t x[33]; } Block33;
void move_33(uint8_t *out,const uint8_t *input){*(Block33*)out=*(const Block33*)input;}
void clear_33(uint8_t *out,uint8_t n){Block33 s={{0}};s.x[n%33]=n;*(Block33*)out=s;}

void constant_words(uint32_t *p){for(int i=0;i<=62;++i)p[i]=0x12803475;}
void constant_bytes(uint8_t *p,unsigned n){for(unsigned i=0;i<n;++i)p[i]=0xfe;}
void constant_halves(uint16_t *p,unsigned n){for(unsigned i=0;i<n;++i)p[i]=0xaabd;}
void constant_wide(uint64_t *p,unsigned n){for(unsigned i=0;i<n;++i)p[i]=-11;}
int ascii_key(signed char x) {
    return (unsigned char)(x|32)>='a' && (unsigned char)(x|32)<='z';
}

unsigned eq32(const uint32_t*x,const uint32_t*y,unsigned n){unsigned s=0;for(unsigned i=0;i<n;i++)s+=x[i]==y[i];return s;}
unsigned gt16(const int16_t*x,const int16_t*y,unsigned n){unsigned s=0;for(unsigned i=0;i<n;i++)s+=x[i]>y[i];return s;}
unsigned below(const uint8_t*x,unsigned n,unsigned char t){unsigned s=0;for(unsigned i=0;i<n;i++)s+=x[i]<t;return s;}
unsigned nonzero(const uint8_t*x,unsigned n){unsigned s=0;for(unsigned i=0;i<n;i++)s+=x[i]!=0;return s;}
unsigned searchgt(const int32_t*x,unsigned n,int t){unsigned s=0;for(unsigned i=0;i<n;i++)s+=x[i]>t;return s;}
void fill64(uint64_t *p, unsigned n,uint64_t v){for(unsigned i=0;i<n;++i)p[i]=v;}
void fill32(uint32_t *p, unsigned n,uint32_t v){for(unsigned i=0;i<n;++i)p[i]=v;}

__attribute__((noinline)) static double fp_call(double a,double b) {return a*3+b;}
double mixed_calls(double a,double b,int c) {
 double x,y,v;
 if(c<0) {x=a+4;y=b-3;} else {x=fp_call(b,2);y=fp_call(a,-3);}
 if(c&1) v=fp_call(y,x); else v=x-y;
 return v+b;
}
unsigned count_above(const uint32_t *x,const uint32_t *y,unsigned n) {
    unsigned v=7;
    for(unsigned i=0;i<n;i++) v+=x[i]>=y[i];
    return v;
}
void larger(uint8_t *d,const uint8_t *x,const uint8_t *y,unsigned n) {
    for(unsigned i=0;i<n;++i) d[i]=x[i]>y[i]?x[i]:y[i];
}
void smaller(int16_t *d,const int16_t *x,const int16_t *y,unsigned n) {
    for(unsigned i=0;i<n;++i) d[i]=x[i]<=y[i]?x[i]:y[i];
}
unsigned common_bits(const unsigned *x,unsigned n) {
    unsigned v=0xfedcba98u;
    for(unsigned i=0;i<n;++i) v&=x[i];
    return v;
}


typedef struct { uint64_t x,y,z; } Triple;
uint64_t gather24(const void *data,const unsigned *index,unsigned n) {
    const Triple *p=data;
    uint64_t v=17;
    for(unsigned i=0;i<n;++i) v+=p[index[i]&7].z;
    return v;
}
__attribute__((noinline)) static double subtract_mixed(double a,int b,double c,unsigned d) {
    return a-b+c*2+d;
}
double choose_result(double a,double b,int op) {
    double x;
    switch(op&3) {
    case 0:x=a*b;break;
    case 1:x=subtract_mixed(a,5,b,6);break;
    case 2:x=subtract_mixed(b,7,a,2);break;
    default:x=b-a;break;
    }
    return x+a;
}

#define CHECK(x) do { if (!(x)) { printf("FAIL %d\n",__LINE__); return 1; } } while (0)
int main(void) {
    for (int n=0;n<34;++n) for (int shift=-3;shift<=5;++shift) {
        float a[64], b[64], x[64];
        double c[64], d[64];
        uint32_t g[64], h[64], j[64];
        uint8_t m[64], q[64], r[64];
        for (int i=0;i<64;++i) {
            a[i]=b[i]=(float)(i-21); x[i]=(float)(7-i);
            c[i]=d[i]=(double)(i+1);
            g[i]=h[i]=i*0x735625a3u; j[i]=i*0xfafafafau+37u;
            m[i]=q[i]=i*23; r[i]=257-i*5;
        }
        uint32_t words=17, parity=123, bytes=0, dot32=0, dotw=0;
        int16_t lo[64],hi[64],low[64];
        for(int k=0;k<64;++k) {
            lo[k]=(k&2)?(int16_t)g[k]:-32768;
            hi[k]=(k&2)?(int16_t)j[k]:-32768;
        }
        int k=n;
        while(k>0) {
            --k;
            bytes+=m[k]; words+=g[k]; parity^=g[k];
            dot32+=g[k]*j[k]; dotw+=(unsigned)(lo[k]*hi[k]);
        }
        CHECK(sum(g,n)==words && xorr(g,n)==parity && sum8(m,n)==bytes);
        CHECK(dot16(lo,hi,n)==dotw && dotu(g,j,n)==dot32);
        uint8_t top_bytes[34];
        larger(top_bytes,m,r,n);
        smaller(low,lo,hi,n);
        unsigned bits=0xfedcba98u;
        for (k=n-1;k>=0;--k) {
            CHECK(top_bytes[k]==(m[k]<r[k]?r[k]:m[k]));
            CHECK(low[k]==(lo[k]>hi[k]?hi[k]:lo[k]));
            bits&=j[k];
        }
        CHECK(common_bits(j,n)==bits);
        unsigned u16=7,s16=3;
        uint64_t u32=9,s32=13;
        for (k=n-1;k>=0;--k) {
            u16+=(uint16_t)lo[k]; s16+=lo[k]; u32+=j[k]; s32+=(int32_t)g[k];
        }
        CHECK(sum_s16(lo,n)==s16 && sum_u16((uint16_t*)lo,n)==u16);
        CHECK(sum_s32((int32_t*)g,n)==s32 && sum_u32(j,n)==u32);
        uint32_t product[64];
        plus_bias(product,g,123,n);
        for (k=0;k<n;++k) CHECK(product[k]==g[k]+123);
        scale_bias(product,g,j,0x87654321,n);
        for (k=0;k<n;++k) CHECK(product[k]==g[k]*j[k]+0x87654321u);
        scale16(low,lo,hi,n);
        for(k=0;k<n;++k) CHECK(low[k]==(int16_t)(lo[k]*hi[k]));
        unsigned match=1;
        for(k=0;k<n;++k) match+=m[k]!=r[k];
        CHECK(matches(m,r,n)==match);
        unsigned equal=0,above=0,small=0,nz=0;
        for (k=n-1;k>=0;--k) {
            equal+=g[k]==j[k]; above+=lo[k]>hi[k];
            small+=m[k]<131; nz+=m[k]!=0;
        }
        CHECK(eq32(g,j,n)==equal && gt16(lo,hi,n)==above);
        CHECK(below(m,n,131)==small && nonzero(m,n)==nz);
        unsigned at_least=7;
        for (k=n-1;k>=0;--k) at_least+=g[k]>=j[k];
        CHECK(count_above(g,j,n)==at_least);
        uint64_t wide[35];
        wide[n]=3;
        fill64(wide,n,UINT64_C(0xfedcba9812345678));
        for (k=0;k<n;++k) CHECK(wide[k]==UINT64_C(0xfedcba9812345678));
        CHECK(wide[n]==3);
        unsigned expected=0,top=0xac;
        for(k=0;k+3<n;k+=4) {
            if (m[k]&1) top=m[k+3];
            expected^=m[k]|(m[k+1]<<8)|(m[k+2]<<16)|(top<<24);
            expected+=((m[k]+3)&255)|(((m[k+1]+m[k])&255)<<8)|(((m[k+2]+top)&255)<<16)|(top<<24);
        }
        CHECK(pack_parts(m,n)==expected);
        unsigned size=(shift&1)?3:4;
        expected=15;
        for(k=0;k+size<=n;k+=size) {
            uint32_t hi=size==3?0x69:m[k+3];
            expected=(expected*23)^(m[k]|(m[k+1]<<8)|(m[k+2]<<16)|(hi<<24));
        }
        CHECK(optional_word(m,n-n%size,size)==expected);
        int off=8+shift;
        stream_shift(g+off,g+8,n);
        stream_float(a+off,a+8,n);
        for(k=0;k<n;++k) {
            h[off+k]=(h[8+k]>>7)^0xab123456u;
            b[off+k]=b[8+k]*0.25f;
        }
        scaled(a+off,a+8,x+1,0.25f,n);
        quotients(c+off,c+8,n);
        mix_words(g+off,g+8,j+2,n);
        blend_bytes(m+off,m+8,r+3,n);
        int i=0;
        while (i<n) {
            b[off+i]=b[8+i]+0.25f*x[i+1];
            d[off+i]=d[off+i]/d[i+8];
            h[off+i]=(h[8+i]^j[i+2])-j[i+2];
            q[off+i]=(q[8+i]+r[i+3])^q[8+i];
            ++i;
        }
        for (i=0;i<64;++i) {
            CHECK(a[i]==b[i] && c[i]==d[i]);
            CHECK(g[i]==h[i] && m[i]==q[i]);
        }
    }
    float u[2]={2,-7},v[2]={3,5};
    CHECK(mix_fp(1.5,0)==2 && mix_fp(1.5,1)==22);
    unsigned char record[6]={21,21,21,21,21,21};
    CHECK(emit_word(record+2,-1,0x76543210,3)==0x76543213 && record[0]==21 && record[1]==16 && record[3]==84 && record[4]==21);
    CHECK(emit_word(record+1,0,0xffab0712,4)==0xffab0716 && record[4]==255 && record[5]==21);
    CHECK(escape_word(0x12345678,1)==0x78787878);
    int16_t edge[9]={-32768,-32768,-32768,-32768,0,0,1,-1,5};
    int16_t right[9]={-32768,-32768,32767,32767,1,1,-2,-3,7};
    CHECK(wide_dot(edge,right,9)==65603);
    uint32_t partial[6]={6,7,8,9,10,11};
    prefix_add(partial,partial,6);
    CHECK(partial[1]==13 && partial[4]==40 && partial[5]==51);
    Block33 payload={{1,2,3}},duplicate;
    move_33(duplicate.x,payload.x);
    CHECK(duplicate.x[2]==3 && duplicate.x[32]==0);
    clear_33(duplicate.x,32);
    CHECK(duplicate.x[0]==0 && duplicate.x[2]==0 && duplicate.x[32]==32);
    uint32_t filled[64]={0};
    constant_words(filled);
    CHECK(filled[0]==0x12803475 && filled[62]==filled[0] && filled[63]==0);
    for(int letter=-128;letter<128;++letter)
        CHECK(ascii_key(letter)==((letter>=65 && letter<=90) || (letter>=97 && letter<=122)));
    Triple records[8];
    unsigned indices[5]={0,17,15,2,11};
    for(unsigned k=0;k<8;++k) records[k].z=11*k;
    CHECK(gather24(records,indices,5)==160);
    CHECK(choose_result(3,4,0)==15 && choose_result(3,4,1)==15);
    CHECK(choose_result(3,4,2)==8 && choose_result(3,4,3)==4);
    float pairs[4];
    split_pair(pairs,u,v);
    CHECK(pairs[0]==-7 && pairs[1]==-1 && pairs[2]==17 && pairs[3]==-3);
    products(u,u,v);
    CHECK(u[0]==41 && u[1]==-11);
    CHECK(differences(2,4,8)==60);
    CHECK(combine(1,2,3,2)==0);
    CHECK(live_across(7,2,0)==-7 && live_across(7,2,1)==17);
    CHECK(mixed_calls(7,2,-1)==10 && mixed_calls(7,2,1)==64);
    CHECK(reinterpret(-3.5)==UINT64_C(0xc00c000000000000));
    puts("ALL PASSED");
    return 0;
}
