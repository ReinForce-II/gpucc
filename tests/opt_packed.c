#include <stdio.h>
#include <stdint.h>

// Separate TU: this translation unit intentionally contains no qualified
// accesses. Non-multiples of eight must keep the original loop state.
unsigned short *sat(unsigned short *p, unsigned n, unsigned delta) {
    if (n) do {
        unsigned v=*--p;
        *p=v>=delta ? v-delta : 0;
    } while (--n);
    return p;
}

uint64_t sums(const unsigned char *p, unsigned n, uint64_t x, uint64_t y) {
    while (n--) {
#define STEP(i) x+=p[i]; y+=x
        STEP(0); STEP(1); STEP(2); STEP(3);
        STEP(4); STEP(5); STEP(6); STEP(7);
        STEP(8); STEP(9); STEP(10); STEP(11);
        STEP(12); STEP(13); STEP(14); STEP(15);
#undef STEP
        p+=16;
    }
    return x^(y*17);
}

// Both loads must see the original bytes, including for dst == src+1.
void pair_copy(uint64_t *dst, const uint64_t *src) {
    uint64_t a=src[0], b=src[1];
    dst[0]=a; dst[1]=b;
}

// The opposite contract: a later read may observe an earlier write.
void forward_copy(uint64_t *dst, const uint64_t *src, uint64_t *end) {
    do {
        dst[0]=src[0]; dst[1]=src[1]; dst[2]=src[2]; dst[3]=src[3];
        dst+=4; src+=4;
    } while (dst<end);
}

int main(void) {
    unsigned short a[82];
    unsigned deltas[]={0,1,9,32768,65534,65535,65536,0xffffffffu};
    for (unsigned k=0;k<8;k++) for (unsigned n=0;n<=80;n++) {
        unsigned delta=deltas[k];
        for (unsigned j=0;j<82;j++) a[j]=(j*39107+17)&65535;
        if (sat(a+1+n,n,delta)!=a+1) return 1;
        for (unsigned j=0;j<82;j++) {
            unsigned v=(j*39107+17)&65535;
            if (j && j<=n) v=v<delta ? 0 : v-delta;
            if (a[j]!=v) return 2;
        }
    }
    unsigned char bytes[272];
    for (unsigned i=0;i<272;i++) bytes[i]=i<32 ? 255 : (i*137)&255;
    for (unsigned off=0;off<16;off++) {
        uint64_t x=UINT64_MAX-31, y=UINT64_MAX-67;
        for (unsigned i=0;i<256;i++) {
            x+=bytes[off+i]; y+=x;
            if (i%16==15 && sums(bytes+off,(i+1)/16,UINT64_MAX-31,UINT64_MAX-67)!=(x^(y*17))) return 3;
        }
    }
    for (unsigned off=0;off<=16;off++) {
        uint64_t got[64], want[64];
        for (unsigned i=0;i<64;i++) got[i]=want[i]=i*97+11;
        pair_copy(got+off,got+8);
        if (got[off]!=want[8] || got[off+1]!=want[9]) return 4;
        for (unsigned i=0;i<64;i++) got[i]=want[i];
        for (unsigned i=0;i<48;i++) want[off+i]=want[8+i];
        forward_copy(got+off,got+8,got+off+48);
        for (unsigned i=0;i<64;i++) if (got[i]!=want[i]) return 5;
    }
    puts("PACKED INTEGER TEST: ALL PASSED");
    return 0;
}
