#include <stdio.h>
#include <stdint.h>

// glibc's non-GNU compatibility macro otherwise erases the prototype attribute.
#ifdef __attribute__
#undef __attribute__
#endif

static volatile unsigned seed = 7;
static volatile unsigned calls;
#define CHECK(e) do { if (!(e)) { printf("FAIL line %d: %s\n", __LINE__, #e); return 1; } } while (0)

static inline unsigned scale(unsigned x) {
    unsigned same = x + 3;
    return same * 5;
}
static inline unsigned nested(unsigned x) { return scale(x) + 2; }
unsigned probe_inline(unsigned x) {
    unsigned same = x + 9;
    unsigned result = nested(x++);
    return result + same + x;
}
static inline unsigned keep(unsigned) __attribute__((noinline));
static inline unsigned keep(unsigned x) { return x * 3 + 1; }
unsigned probe_keep(unsigned x) { return keep(x); }
unsigned probe_indirect(unsigned (*fn)(unsigned), unsigned x) { return fn(x); }
static inline unsigned recur(unsigned n) { return n ? n + recur(n-1) : 0; }
static inline unsigned seven(unsigned a, unsigned b, unsigned c, unsigned d,
                             unsigned e, unsigned f, unsigned g) {
    return a+b+c+d+e+f+g;
}
static inline unsigned not_leaf(unsigned x) { calls++; return keep(x); }
unsigned probe_limit(unsigned x) {
    return scale(x)+scale(x)+scale(x)+scale(x)+scale(x)+scale(x)+scale(x)+scale(x)+scale(x)+scale(x);
}
unsigned probe_stack(unsigned x) { return seven(1,2,3,4,5,6,x) + not_leaf(x); }

static unsigned long scan_loop(const unsigned long *v, unsigned long n, unsigned long start) {
    unsigned long pos = start;
    if (start >= n) goto done;
    while (pos < n && v[pos] != 0) ++pos;
    if (pos < n) pos = scale((unsigned)pos);
done:
    return pos;
}
static unsigned scaled(unsigned *d, const unsigned *x, const unsigned *y, unsigned n) {
    unsigned sum = 0;
    for (unsigned i = 0; i < n; ++i) {
        d[i] = x[i] & y[i];
        sum |= d[i];
    }
    return sum;
}

static unsigned branch(int x, unsigned y) {
    unsigned z = y;
    for (unsigned i=0; i<7; ++i) {
        if (__builtin_expect(x < (int)i, 1)) z += y; else z ^= i;
        y += 3;
    }
    return z + y;
}
static uint64_t widen(uint64_t x) {
    unsigned y = (unsigned)x;
    return (uint64_t)y + ((uint64_t)(int)y >> 32);
}
// Both arms of a type-dependent comparison are constant after lowering.
// The external symbol must be unreachable; a variable condition must stay live.
#ifdef __OPTIMIZE__
extern void invalid_width(void);
#define WIDTH_MASK(x) (((__typeof__(x))-1 < (__typeof__(x))1) ? 2 : (1 + 2 * (sizeof(x) < 4)))
static unsigned widths(unsigned long x, unsigned long y) {
    if (!(WIDTH_MASK(x) & WIDTH_MASK(y))) invalid_width();
    if (x < y) return x;
    return y;
}
#endif
static unsigned alias(unsigned x) {
    volatile unsigned box[3] = {123, x, 456};
    volatile unsigned *p = box + 1;
    *p += x;
    return box[0] + box[1] + box[2];
}

uint64_t chain(uint64_t x, const uint64_t *p) {
    asm volatile("addq %1,%0; adcq %2,%0\n\tadcq %3,%0; adcq $0,%0"
                 : "+r"(x) : "m"(p[0]), "m"(p[3]), "m"(p[5]) : "cc", "memory");
    return x;
}
static uint64_t reg_add(uint64_t x, uint64_t y) {
    asm volatile("addq %[rhs],%[out]" : [out] "+r"(x) : [rhs] "r"(y) : "cc");
    return x;
}
static uint64_t alias_chain(uint64_t s, const void *p) {
    asm("addq 2*8(%[b]),%[s]; adcq (%[b]),%[s]; adcq $0,%[s]"
        : [s] "+r"(s) : [b] "r"(p), "m"(*(const char (*)[24])p) : "cc");
    return s;
}
static unsigned scan_seed(unsigned x) {
    int bit;
    asm("bsfl %1,%0" : "=r"(bit) : "rm"(x), "0"(-1) : "cc");
    return bit + 1;
}
static unsigned once_chain(unsigned s, const unsigned *p, unsigned *i) {
    asm volatile("addl %1,%0; adcl $0,%0"
                 : "+r"(s) : "m"(p[(*i)++]) : "cc", "memory");
    return s;
}
static int fallback(unsigned x) {
    unsigned y, z;
    asm volatile("" ::: "memory");
    asm volatile("movl %1,%0; addl $2,%0" : "=&r"(y) : "a"(x) : "cc", "rbx", "r12");
    asm volatile("cmpl $9,%1" : "=@cce"(z) : "r"(y));
    if (!z) return 0;
    asm goto("testl %0,%0; jnz %l[yes]" : : "r"(x) : "cc" : yes);
    return 0;
yes:
    return 1;
}

// Dispatch must preserve source-order fallthrough, gaps and full-width keys.
static int dispatch(int k) {
    int n = 0;
    switch (k) {
        case 11: ++n;
        case -7 ... -3: n += 5; break;
        case 37: case 38: case 39: return 7;
        case -2147483647: return 8;
        case 400: return 11;
        case 0: return 3;
        default: return -1;
    }
    return n;
}
static int dense(int k) {
    switch (k) {
        case 3: return 5;
        case -4: return 21;
        case -3 ... -1: return 8;
        case 2: return 3;
        case 5: return 34;
        case 6: return 1;
        case 8: return 55;
        case 10: return 2;
        case 11: return 13;
        default: return 0;
    }
}
static int dense_asm(unsigned k) {
    asm volatile("addl $1,%0" : "+r"(k) : : "cc");
    switch (k) {
        case 1: return 3; case 2: return 8; case 3: return 5; case 4: return 6;
        case 5: return 4; case 6: return 0; case 7: return 9; case 8: return 7;
        case 9: return 2; case 10: return 1;
    }
    return -1;
}
static int wide_switch(uint64_t k) {
    switch (k) {
        case UINT64_MAX: return 3;
        case 0x100000004ULL: return 4;
        case 0: return 5;
        case 0x8000000000000000ULL: return 6;
        case 1: return 7;
    }
    return -1;
}

static int copies(unsigned n) {
    unsigned char buf[24], src[24];
    for (unsigned j=0; j<24; ++j) { buf[j]=99; src[j]=j+n; }
    unsigned i=1, j=2;
    void *ret=__builtin_memcpy(buf+i++, src+j++, 15);
    if (ret!=buf+1 || i!=2 || j!=3 || buf[0]!=99 || buf[16]!=99) return 0;
    for (unsigned t=0; t<15; ++t) if (buf[t+1]!=t+2+n) return 0;
    ret=__builtin_memcpy(buf+i++, src+j++, 0);
    return ret==buf+2 && i==3 && j==4 && buf[2]==n+3;
}

// Long mixed GP/XMM function with a loop backedge and many simultaneous
// live values. Compare its recurrence to a separate, compact reference.
#define MIX_STEP(x,y) do { (x) = ((x) ^ (y)) * 33u + 17u; } while (0)
#define MIX4(x,y) MIX_STEP(x,y); MIX_STEP(x,y); MIX_STEP(x,y); MIX_STEP(x,y)
#define MIX16(x,y) MIX4(x,y); MIX4(x,y); MIX4(x,y); MIX4(x,y)
static unsigned mixed(unsigned x, double d) {
    for (unsigned n=0; n<5; ++n) {
        unsigned y=(unsigned)(d+n);
        MIX16(x,y); MIX16(x,y); MIX16(x,y); MIX16(x,y);
        d += (double)(x&7u) * 0.5;
    }
    return x;
}
static unsigned compact(unsigned x, unsigned half) {
    for (unsigned n=0; n<5; ++n) {
        for (unsigned j=0; j<64; ++j) MIX_STEP(x,half/2+n);
        half += x&7u;
    }
    return x;
}

struct pair { unsigned long a, b; };
struct triple { unsigned long a, b, c; };
struct pair ends(const struct pair *first, const struct pair *last) {
    struct pair r = {last-first, first-last};
    return r;
}
struct triple range(unsigned n) {
    struct triple r = {0, 1, 3};
    for (unsigned i=0; i<n; ++i) {
        r.a+=i;
        r.b+=r.a;
        r.c^=r.b;
    }
    return r;
}

static inline struct triple slice(unsigned x, unsigned y) {
    struct triple r={x+y, x*y, x^y};
    if (x<y) r.a+=r.b;
    return r;
}
static __attribute__((noinline)) unsigned external_step(unsigned x) { return x*17u+3; }
static inline unsigned wrapper(unsigned x, unsigned y) {
    return x>y ? y+external_step(x) : x+external_step(y);
}
unsigned call_wrappers(unsigned x, unsigned y) {
    struct triple r=slice(x,y);
    return (unsigned)(r.a+2*r.b+3*r.c)+wrapper(x,y);
}

// Check both running addresses on each short-circuit edge, including the
// last mismatch and the all-equal fallthrough.
unsigned guarded(const unsigned char *p, const unsigned char *q) {
    const unsigned char *a=p, *b=q;
    unsigned equal=*++p==*++q && *++p==*++q && *++p==*++q && *++p==*++q &&
                   *++p==*++q && *++p==*++q && *++p==*++q && *++p==*++q;
    return (unsigned)(p-a)*100+(unsigned)(q-b)*2+equal;
}

// Low-byte register encodings, promoted comparisons and sign-extended
// memory immediates must not change the width of a volatile operation.
unsigned narrow_match(volatile unsigned char *p, volatile unsigned short *q,
                      unsigned int x, unsigned int y) {
    return (p[1]==p[3]) + 2*(q[1]==q[3]) + 4*(p[1]==x) + 8*(q[1]==y)
        + 16*(p[1]==0xff) + 32*(q[1]==0xff80) + 64*(p[0]==0);
}
void set_fields(volatile unsigned char *p, volatile unsigned short *q,
                volatile unsigned *v, volatile uint64_t *wide) {
    p[1]=255; q[1]=65408; v[1]=0x80000000u;
    wide[1]=UINT64_MAX; wide[2]=0xffffffffu;
}

unsigned long scaled_product(unsigned x) {
    return ((unsigned long)(x*2u) << 32) | (x*4294967291u);
}

unsigned predicates(unsigned a, unsigned b, unsigned c) {
    if ((a<b) & (b<=c)) return 1;
    if ((a>c) | (a==b)) return 2;
    return 3;
}

unsigned join_pair(unsigned x, unsigned y) {
    struct pair32 { unsigned a, b; } first={x,y}, second={y+3,x+5};
    struct pair32 *p=(x&1) ? &first : &second;
    p->a += (x&2) ? (y&1 ? p->b : x) : p->b+5;
    return first.a+first.b*3+second.a*5+second.b*7;
}

static inline uint64_t low_fields(uint64_t x) {
    union { uint64_t wide; unsigned char b; unsigned short h; signed char sb; short sh; } u;
    u.wide=x;
    return (uint64_t)u.b + ((uint64_t)u.h << 8) + ((uint64_t)(u.sb+128) << 24) +
           ((uint64_t)(u.sh+32768) << 32);
}

unsigned partial_slot(unsigned x) {
    union { unsigned word; signed char b; short half; } u;
    u.word=0xff81u;
    int lo=u.b, hi=u.half;
    u.word=x; u.b=7;
    return u.word+(unsigned)(lo+hi);
}

unsigned bucket(unsigned x) {
    switch (x & 15u) {
    case 0: return x+11;
    case 1: return x+17;
    case 2: return x+5;
    case 3: return x+6;
    case 5: return x+9;
    case 6: return x+7;
    case 7: return x+21;
    case 8: return x+12;
    case 9: return x+43;
    case 10: return x+56;
    case 11: return x+9;
    default: return x+3;
    }
}

struct stream_state { unsigned long bits; unsigned used, limit; };
static inline void append_bits(struct stream_state *s, unsigned x, unsigned len) {
    s->bits|=(unsigned long)x<<s->used;
    s->used+=len;
}
static inline void append_pair(struct stream_state *s, unsigned x) {
    append_bits(s,x,5);
    append_bits(s,x+1,5);
}
unsigned long packed(unsigned x) {
    struct stream_state a={0,0,20}, b={0,1,21};
    append_pair(&a,x);
    append_pair(&b,x+2);
    if (a.used<b.used) append_pair(&a,x+4);
    append_pair(&b,x+6);
    return (a.bits+b.bits)*3+(a.limit-a.used)+(b.limit-b.used);
}

void reduce_unsigned(unsigned short *p, unsigned step, unsigned n) {
    while (n--) {
        unsigned v=*--p;
        *p=v>=step ? v-step : 0;
    }
}
unsigned choose_unsigned(unsigned x, unsigned y) {
    return x>y ? x : y;
}

// Nested calls keep both stack locals and register values live while
// crossing an odd/even number of saved-register pushes.
static __attribute__((noinline)) unsigned framed(unsigned x, unsigned n) {
    volatile unsigned a[3]={x+1,x+3,x+5};
    if (!n) return a[0];
    unsigned v=framed(x+2,n-1);
    return v+x+a[n%3];
}

typedef unsigned index_word;
static const index_word coefficient=0xffedcba9u;
static const int negative=-7;
static volatile const unsigned observed=5;
const unsigned *coefficient_address(void) { return &coefficient; }
unsigned literal_mix(unsigned x) { return coefficient*x + observed + negative; }

unsigned hashed_bit(index_word x) {
    static const index_word pos[32]={0,1,2,6,3,11,7,16,4,14,12,21,8,23,17,26,31,5,10,15,13,20,22,25,30,9,19,24,29,18,28,27};
    return pos[((x & -x) * 0x04653adfu) >> 27];
}
static inline unsigned low_scan(unsigned x) {
    static const unsigned positions[32]={0,1,2,6,3,11,7,16,4,14,12,21,8,23,17,26,31,5,10,15,13,20,22,25,30,9,19,24,29,18,28,27};
    return positions[((x & -x) * 0x04653adfu) >> 27];
}
unsigned split_scan(uint64_t x) {
    unsigned lo=x, hi=x>>32;
    return lo ? low_scan(lo) : 32+low_scan(hi);
}
unsigned modified_bit(index_word x) {
    static const index_word pos[32]={0,1,2,6,3,11,7,16,4,14,12,21,8,23,17,26,75,5,10,15,13,20,22,25,30,9,19,24,29,18,28,27};
    return pos[((x & (0u-x)) * 0x04653adfu) >> 27];
}

unsigned joined_steps(unsigned x, unsigned count) {
    unsigned step, bits;
    if (x & 1) { step=3; bits=6; }
    else { step=4; bits=6; }
    for (unsigned i=0;i<count;++i) {
        x = (x<<bits) + step;
        if (i==2) step++;
    }
    return x;
}

long scaled_index(unsigned x, unsigned y) {
    return (long)(int)(x*2u)+(long)(int)(y*0x80000000u);
}

unsigned narrow_shift(unsigned u) {
    return (u>>5 & 0x7fffff) ^ ((int)u>>3) ^ (u<<7);
}

uint64_t indexed_mix(uint64_t *out, const uint64_t *in, unsigned i, unsigned j) {
    uint64_t first=in[i];
    out[j]=first*0xabcde123456789abULL;
    uint64_t next=in[j];
    out[i]=next+first;
    return out[j]^first;
}

unsigned quotient(unsigned n) { return n/37; }
unsigned residue(unsigned n) { return n%255; }
uint64_t scaled_word(uint64_t n) { return (n<<19)*0x65543210987ULL; }

unsigned compare_fields(const unsigned char *p, const signed char *s, const unsigned short *h) {
    return (128>p[0]) + 2u*(p[1]>=200) + 4u*(s[0]<0) + 8u*(s[1]>=-36) +
           16u*(h[0]>52000) + 32u*(h[1]<=256) + 64u*(p[0]>300) + 128u*(-129<s[0]);
}

unsigned char *copy_three(unsigned char *dst, const unsigned char *src, unsigned n) {
    while (n>=3) {
        *dst++=*src++; *dst++=*src++; *dst++=*src++;
        n-=3;
    }
    return dst;
}

unsigned threaded(const unsigned char *p, unsigned x) {
    for (;;) {
        if (!x) x=47;
        switch (*p++ & 31) {
#define ARM(i) case i: x=(x*31u + (23+i)) ^ (x>>5); \
    x=((x<<3) | (x>>29))+i; x=(x<<13)^(x*9u); x^=x>>11; break
        ARM(0); ARM(1); ARM(2); ARM(3); ARM(4); ARM(5); ARM(6);
        ARM(7); ARM(8); ARM(9); ARM(10); ARM(11); ARM(12); ARM(13);
        ARM(14); ARM(15); ARM(16); ARM(17); ARM(18); ARM(19);
#undef ARM
        default: return x;
        }
    }
}

// A nonzero high half is not proof that the low word is nonzero.
unsigned guarded_words(uint64_t x, unsigned *count) {
    if (x) {
        ++*count;
        if (!(unsigned)x) return 13;
        if (x) return 17;
    }
    return 19;
}

// One predecessor can invalidate a narrowing even when both paths
// produce a low word with the same sign bit.
uint64_t join_width(unsigned arm, unsigned n, const unsigned short *p) {
    uint64_t v;
    if (arm==0) v=p[0];
    else if (arm==1) v=p[1];
    else v=((uint64_t)n<<32)+0x80008022u;
    return ((uint64_t)(unsigned short)v<<32)+(unsigned)v;
}

// The optional arm can replace a saved base, its index, or the actual
// reaching pointer. They need not agree at the join.
unsigned saved_field(const unsigned* base, unsigned index, unsigned arm) {
    const unsigned* p=base+index;
    if (arm&1) ++base;
    if (arm&2) ++index;
    if (arm&4) p=base+index;
    return *p+3*base[index];
}

uint64_t side_entry(uint64_t x, const uint64_t *p, unsigned arm) {
    uint64_t a=p[0]+x;
    if (arm==0) return a+1;
    uint64_t b=p[1]^a;
    if (arm==1) return b-x;
    if ((x<10) & (a<b)) return b;
    return a;
}

struct Packet { uint64_t length,off,tag; };
uint64_t packet_value(unsigned a, struct Packet v, unsigned b) {
    if (a&1) v.off+=b;
    return (v.length+a)*v.tag+v.off*b;
}
// By-value stack arguments must not alias the caller, even on a cold
// nested call that also has more than six GP arguments.
static uint64_t cold_packet(struct Packet v, unsigned a, unsigned b, unsigned c,
                            unsigned d, unsigned e, unsigned f, unsigned g) __attribute__((noinline));
static uint64_t cold_packet(struct Packet v, unsigned a, unsigned b, unsigned c,
                            unsigned d, unsigned e, unsigned f, unsigned g) {
    return v.off+v.tag+a+b+c+d+e+f+g;
}
static inline uint64_t adjust_packet(unsigned a, struct Packet v, unsigned b,
                                     unsigned c, unsigned d, unsigned e, unsigned f, unsigned g) {
    v.off+=a;
    if (a&1) return cold_packet(v,a,b,c,d,e,f,g);
    return v.off+g+v.length;
}
uint64_t packet_path(unsigned a, struct Packet *v) {
    return adjust_packet(a++,*v,2,3,4,5,6,7)+v->tag;
}
unsigned flag_arm(unsigned x) {
    if (x&0x00801004u) return x+3;
    return x*7;
}
unsigned bits_equal(uint64_t a, uint64_t b) {
    if ((unsigned)(a+b)==0) return (a+b)==0 ? 17 : 33;
    return (int)(a+b)<0 ? 7 : 11;
}
uint64_t high_chunks(const uint64_t *p, unsigned n, unsigned bits) {
    uint64_t sum=0;
    for (unsigned i=0;i<n;++i) {
        sum+=p[i]>>(64-bits);
        sum^=(p[i]*3)>>(64-bits);
    }
    return sum;
}
static unsigned cold_count;
__attribute__((noinline)) unsigned cold_choice(unsigned x) {
    ++cold_count;
    return (x^9)+2;
}
unsigned joined_choice(unsigned x, unsigned y) {
    unsigned result;
    if (x>y) result=x-y;
    else result=cold_choice(x);
    return result+(y ? cold_choice(y) : 5);
}


// Enter at the range check; the equality exit and the range exit have
// different live values. An early mismatch must not advance either input.
unsigned mismatch_at(const unsigned* p, const unsigned* q, unsigned n) {
    const unsigned* end=p+n;
    while (p!=end) {
        if (*p!=*q) return (end-p)*7u + (*q<*p);
        ++p; ++q;
    }
    return 0;
}
unsigned emit_pairs(unsigned char *d, unsigned x, unsigned n) {
    unsigned char* start=d;
    while (n--) {
        *d++=x; *d++=x>>8;
        x+=257;
    }
    return d-start;
}

uint64_t low_group(uint64_t n) {
    uint64_t bits=(n^(n-1))&0x0101010101010100ULL;
    return bits*0x0101010101010101ULL >> 56;
}
uint64_t near_group(uint64_t n) {
    uint64_t bits=(n^(n-1))&0x0101010101000100ULL;
    return bits*0x0101010101010101ULL >> 56;
}
unsigned narrow_pair(const signed char *p, const short *q) {
    return (unsigned char)*p+3u*(unsigned short)*q;
}

unsigned mask_fields(const volatile signed char *p, const volatile unsigned short *s,
                     const volatile unsigned *d, const volatile uint64_t *q, unsigned i) {
    unsigned r=0;
    if (p[i]&0x104) r+=1;
    if (s[i]&0x8080) r+=2;
    if (d[i]&0x80000010u) r+=4;
    if (q[i]&~31ULL) r+=8;
    return r;
}
unsigned tail_mix(unsigned a, unsigned b) { return a*13+b; }
unsigned tail_only(unsigned a) { return tail_mix(a+1,a-1); }
unsigned tail_branch(unsigned a) {
    if (a&1) return tail_mix(a,9);
    return a+tail_mix(a,3);
}
unsigned read_local(const unsigned *a) { return *a+3; }
unsigned with_address(unsigned a) { unsigned t=a*7; return read_local(&t); }

int main(void) {
    unsigned x = seed;
    signed char tiny[3]={0,-128,4}; unsigned short half[3]={1,128,0x8000};
    unsigned full[3]={1,0x80000000u,16}; uint64_t huge[3]={31,1ULL<<60,32};
    CHECK(!mask_fields(tiny,half,full,huge,0));
    CHECK(mask_fields(tiny,half,full,huge,1)==15 && mask_fields(tiny,half,full,huge,2)==15);
    CHECK(tail_only(x)==110 && tail_branch(x)==100 && tail_branch(x+1)==115);
    CHECK(with_address(x)==52);
    signed char minus=-1; short neg=-32767;
    CHECK(narrow_pair(&minus,&neg)==255+3*32769);
    CHECK(low_group(0)==7 && near_group(0)==6);
    for (unsigned j=0;j<64;++j) {
        uint64_t word=(1ULL<<j) | (0x5aULL<<j);
        CHECK(low_group(word)==j/8);
        CHECK(near_group(word)==j/8-(j>=16));
    }
    unsigned equal[9]={0}, other[9]={0};
    unsigned char pairs[20]={0};
    for (unsigned n=0;n<=9;++n) {
        CHECK(mismatch_at(equal,other,n)==0);
        for (unsigned j=0;j<n;++j) {
            equal[j]=1;
            CHECK(mismatch_at(equal,other,n)==7*(n-j)+1);
            CHECK(mismatch_at(other,equal,n)==7*(n-j));
            equal[j]=0;
        }
        CHECK(emit_pairs(pairs+1,0x1234,n)==2*n && !pairs[0] && !pairs[2*n+1]);
        for (unsigned j=0;j<n;++j) CHECK(pairs[2*j+1]==0x34+j && pairs[2*j+2]==0x12+j);
    }
    struct Packet pkt={53,0x100000001ULL,11};
    CHECK(packet_value(x,pkt,5)==660+(pkt.off+5)*5 && pkt.off==0x100000001ULL);
    CHECK(packet_value(x+1,pkt,3)==671+pkt.off*3);
    CHECK(packet_path(x,&pkt)==pkt.off+7+22+7+27);
    CHECK(packet_path(x+1,&pkt)==pkt.off+8+7+53+11 && pkt.off==0x100000001ULL);
    CHECK(flag_arm(x)==10 && flag_arm(x+1)==56);
    CHECK(joined_choice(x,0)==12 && cold_count==0);
    CHECK(joined_choice(x,1)==16 && cold_count==1);
    CHECK(joined_choice(x,9)==18 && cold_count==3);
    CHECK(bits_equal(UINT64_MAX-6,x)==17 && bits_equal(0xfffffff9u,x)==33);
    CHECK(bits_equal(0x7ffffff9u,x)==7 && bits_equal(0x100000000ULL,x)==11);
    uint64_t chunks[3]={1,0x6700000000000000ULL,UINT64_MAX};
    CHECK(high_chunks(chunks,3,x+1)==430 && high_chunks(chunks,3,1)==0);
    uint64_t pair[2]={19,0x100000000ULL};
    for (unsigned n=0;n<16;++n) {
        uint64_t a=n+19, b=pair[1]+a;
        CHECK(side_entry(n,pair,0)==a+1);
        CHECK(side_entry(n,pair,1)==b-n);
        CHECK(side_entry(n,pair,2)==(n<10?b:a));
    }
    unsigned fields[5]={3,17,21,51,86};
    for (unsigned arm=0;arm<8;++arm) {
        unsigned v=fields[1+(arm&1)+((arm>>1)&1)];
        CHECK(saved_field(fields,1,arm)==3*v+((arm&4)?v:17));
    }
    unsigned seen=0;
    CHECK(guarded_words((uint64_t)x<<32,&seen)==13 && seen==1);
    CHECK(guarded_words(x,&seen)==17 && seen==2);
    CHECK(guarded_words(0,&seen)==19 && seen==2);
    unsigned short halves_in[2]={0x7fff,0x8013};
    CHECK(join_width(0,x,halves_in)==0x7fff00007fffULL);
    CHECK(join_width(1,x,halves_in)==0x801300008013ULL);
    CHECK(join_width(x,x,halves_in)==0x802280008022ULL);
    unsigned char program[513];
    unsigned expected_state=0;
    for (unsigned i=0;i<512;i++) {
        unsigned op=(i*947+(i>>1)*2371+81)%20;
        program[i]=(unsigned char)op;
        unsigned prev=expected_state ? expected_state : 47;
        unsigned a=(prev*31+23+op) ^ (prev>>5);
        unsigned b=((a<<3)|(a>>29))+op;
        unsigned c=(b<<13)^(b*9);
        expected_state=c^(c>>11);
    }
    program[512]=255;
    CHECK(threaded(program,0)==expected_state);
    uint64_t indexes[5]={11,13,17,19,23};
    uint64_t product=17*0xabcde123456789abULL;
    CHECK(indexed_mix(indexes,indexes,x-5,x-4)==(product^17));
    CHECK(indexes[2]==product+17 && indexes[3]==product && indexes[1]==13 && indexes[4]==23);
    CHECK(indexed_mix(indexes,indexes,x-7,x-7)==((11*0xabcde123456789abULL+11)^11));
    CHECK(quotient(UINT32_MAX-x)==(UINT32_MAX-7)/37 && quotient(x+30)==1);
    CHECK(residue(UINT32_MAX-x)==248 && residue(x+248)==0);
    CHECK(scaled_word(UINT64_MAX-x)==(0xfffffffffffffff8ULL*0x65543210987ULL<<19));
    unsigned char digits[12]={127,200,0,0,0,0,0,0,0,0,0,9};
    signed char signs[2]={-128,-36};
    unsigned short limits[2]={52001,256};
    CHECK(compare_fields(digits,signs,limits)==191);
    CHECK(copy_three(digits+2,digits,x+2)==digits+11);
    for (unsigned i=0;i<11;i++) CHECK(digits[i]==(i%2 ? 200 : 127));
    CHECK(digits[11]==9);
    for (unsigned bit=0;bit<32;++bit) {
        unsigned input=(0xf0012345u^x)<<bit;
        CHECK(narrow_shift(input)==(((input>>5)&0x7fffff) ^ (unsigned)((int)input>>3) ^ (input<<7)));
    }
    CHECK(scaled_index(x+0x80000000u,x)==14L-2147483648L);
    CHECK(scaled_index(0x40000000u,x+1)==-2147483648L);
    CHECK(joined_steps(x,0)==x && joined_steps(x,4)==(((x*64u+3)*64u+3)*64u+3)*64u+4);
    CHECK(joined_steps(x+1,1)==(x+1)*64u+4);
    CHECK(*coefficient_address()==0xffedcba9u && literal_mix(x)==0xffedcba9u*x-2);
    CHECK(hashed_bit(0)==0 && modified_bit(0)==0 && split_scan(0)==32);
    for (unsigned b=0; b<64; ++b) CHECK(split_scan((uint64_t)x<<b)==b);
    for (unsigned i=0;i<32;++i) {
        unsigned v=x<<i;
        CHECK(hashed_bit(v)==i && modified_bit(v)==(i==31 ? 75 : i));
    }
    unsigned expected=x+19;
    for (unsigned j=0; j<9; ++j) expected+=2*(x+j*2)+1+2*((9-j)%3);
    CHECK(framed(x,9)==expected);
    CHECK(packed(x)==3u*((7u+8u*32+11u*1024+12u*32768)+2u*(9u+10u*32+13u*1024+14u*32768)));
    unsigned short clipped[8]={3,0,6,7,8,65535,12,19};
    reduce_unsigned(clipped+7,x,6);
    CHECK(clipped[0]==3 && !clipped[1] && !clipped[2] && !clipped[3]);
    CHECK(clipped[4]==1 && clipped[5]==65528 && clipped[6]==5 && clipped[7]==19);
    CHECK(choose_unsigned(0xffffffffu,x)==0xffffffffu && choose_unsigned(x,0x80000000u)==0x80000000u);
    for (unsigned t=0;t<8;++t) {
        unsigned b=x+t, val=(t&1) ? b : t+5;
        unsigned delta=(t&2) ? ((b&1) ? val : t) : val+5;
        CHECK(join_pair(t,b)==t+3*b+5*(b+3)+7*(t+5)+delta*((t&1)?1:5));
        for (unsigned i=0;i<8;++i)
            CHECK(predicates(t,i,5)==(t<i && i<=5 ? 1 : (t>5 || t==i ? 2 : 3)));
    }
    CHECK(scaled_product(0x80000001u)==0x27ffffffbUL);
    CHECK(scaled_product(0xffffffffu)==0xfffffffe00000005UL);
    CHECK(low_fields(0xeca52348f2348080ULL+x)==0x8707808787ULL);
    CHECK(low_fields(0xffff000000001200ULL+x)==0x920787120707ULL);
    CHECK(partial_slot(0x12345678u+x)==0x12345607u-254);
    unsigned offsets[16]={11,17,5,6,3,9,7,21,12,43,56,9,3,3,3,3};
    for (unsigned i=0; i<64; ++i) CHECK(bucket(i)==i+offsets[i&15]);
    CHECK(call_wrappers(x,9)==(16+63+126+42+7+153+3));
    CHECK(call_wrappers(9,x)==(16+126+42+7+153+3));
    unsigned char left[9]={0}, right[9]={0};
    for (int i=1;i<=8;i++) {
        right[i]=1;
        CHECK(guarded(left,right)==(unsigned)i*102);
        right[i]=0;
    }
    CHECK(guarded(left,right)==817);
    unsigned char bytes[4]={0,1,2,255};
    unsigned short halves[4]={1,2,3,65408};
    unsigned dw[3]={7,0,17};
    uint64_t qw[4]={17,0,0,7};
    set_fields(bytes,halves,dw,qw);
    CHECK(bytes[0]==0 && bytes[2]==2 && halves[0]==1 && halves[2]==3);
    CHECK(dw[0]==7 && dw[1]==0x80000000u && dw[2]==17);
    CHECK(qw[0]==17 && qw[1]==UINT64_MAX && qw[2]==0xffffffffu && qw[3]==7);
    CHECK(narrow_match(bytes,halves,255,65408)==127);
    CHECK(narrow_match(bytes,halves,511,130944)==115);
    bytes[3]--; halves[3]--;
    CHECK(narrow_match(bytes,halves,255,65408)==124);
    struct pair data[9];
    struct pair diff=ends(data+1,data+x);
    CHECK(diff.a==6 && diff.b==(unsigned long)-6);
    struct triple r=range(x);
    CHECK(r.a==21 && r.b==57 && r.c==(3^1^2^5^11^21^36^57));
    CHECK(dispatch(11)==6 && dispatch(-5)==5 && dispatch(-2)==-1);
    CHECK(dispatch(38)==7 && dispatch(-2147483647)==8 && dispatch(400)==11 && dispatch(0)==3);
    CHECK(wide_switch(UINT64_MAX)==3 && wide_switch(0x100000004ULL)==4 && wide_switch(4)==-1);
    CHECK(wide_switch(0x8000000000000000ULL)==6 && wide_switch(1)==7 && wide_switch(0)==5);
    int table[] = {0,21,8,8,8,0,0,3,5,0,34,1,0,55,0,2,13,0};
    for (int k=-5; k<=12; ++k) CHECK(dense(k)==table[k+5]);
    CHECK(dense_asm(0)==3 && dense_asm(x)==7 && dense_asm(10)==-1);
    CHECK(copies(x));
    CHECK(mixed(x,3.5)==compact(x,7));
    CHECK(probe_inline(x) == 76);
    CHECK(probe_keep(x) == 22);
    CHECK(probe_indirect(scale,x) == 50);
    CHECK(recur(x) == 28);
    CHECK(probe_limit(x) == 500);
    CHECK(probe_stack(x) == 50 && calls == 1);
    unsigned long words[5] = {9, 7, 5, 0, 4};
    CHECK(scan_loop(words,5,1) == 30 && scan_loop(words,5,x) == x);
    unsigned lhs[5] = {5, 9, 33, 65, 127}, rhs[5] = {1, 4, 33, 5, 37};
    unsigned out[5] = {0, 0, 0, 0, 123};
    CHECK(scaled(out,lhs,rhs,0) == 0 && scaled(out,lhs,rhs,4) == 33);
    CHECK(out[0] == 1 && out[1] == 0 && out[2] == 33 && out[3] == 1 && out[4] == 123);
    CHECK(scaled(lhs,lhs,rhs,5) == 37 && lhs[4] == 37);
    for (unsigned n=0;n<=9;++n) {
        unsigned buf[11]={255}, mask[9];
        for (unsigned i=0;i<9;++i) mask[i]=255u-(1u<<(i%8));
        CHECK(scaled(buf+1,buf,mask,n)==(n ? 254u : 0u));
        unsigned expected=255;
        for (unsigned i=0;i<n;++i) {
            expected&=mask[i];
            CHECK(buf[i+1]==expected);
        }
        CHECK(buf[n+1]==0);
    }
    CHECK(branch(-3,x) == 147);
    CHECK(branch(7,x) == 28);
    CHECK(widen(0x1234567880000000ULL) == 0x17fffffffULL);
    CHECK(widen(UINT64_MAX) == 0x1fffffffeULL);
    CHECK(widen((uint64_t)0x80000000u) == 0x17fffffffULL);
    CHECK(alias(x) == 593);
#ifdef __OPTIMIZE__
    CHECK(widths(x, x+2) == x && widths(x+1, x) == x);
#endif
    uint64_t v[6] = {UINT64_MAX, 99, 12, 5, 67, UINT64_MAX};
    CHECK(chain(x,v) == 12 && v[1] == 99 && v[4] == 67);
    CHECK(reg_add(x,UINT64_MAX) == 6);
    uint64_t m[3] = {UINT64_MAX, 123, 1};
    CHECK(alias_chain(UINT64_MAX, m) == 1);
    CHECK(scan_seed(0) == 0 && scan_seed(0x80000000u) == 32);
    unsigned in[2] = {1, 42}, i = 0;
    CHECK(once_chain(UINT32_MAX, in, &i) == 1 && i == 1);
    CHECK(fallback(x) == 1 && fallback(x+1) == 0);
    printf("ALL PASSED: %u %u %lu\n", probe_inline(x), branch(-3,x), (unsigned long)chain(x,v));
    return 0;
}
