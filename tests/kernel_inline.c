// Exercise the kernel code model without executing privileged instructions.
extern void invalid_mask(void) __attribute__((__error__("noncontiguous mask")));
static inline unsigned long factor(unsigned long field) {
    if ((field | (field-1)) & ((field | (field-1)) + 1)) invalid_mask();
    return field & -field;
}
static inline unsigned extract(unsigned word, unsigned mask) {
    return (word & mask) / factor(mask);
}
static inline unsigned insert(unsigned word, unsigned mask) {
    return (word & (mask / factor(mask))) * factor(mask);
}
#ifdef NEGATIVE
unsigned bad(unsigned word) { return extract(word, 0x55); }
unsigned dynamic(unsigned word, unsigned mask) { return extract(word, mask); }
#else
static volatile unsigned seed=0xdeadbeef;
static volatile unsigned observed;
static unsigned adjust(unsigned v) { return v+7; }
static inline unsigned callback(unsigned v, unsigned (*fn)(unsigned)) {
    return fn(v)+1;
}
static inline unsigned conditional(unsigned v, _Bool count) {
    if (count) observed++;
    return v*3;
}
unsigned checked_path(unsigned v) __attribute__((section(".noinstr.text")));
unsigned checked_path(unsigned v) {
    return callback(conditional(v,0),adjust);
}
// One helper ends the region and another reopens it. The call between
// them must see a balanced annotation depth on both paths.
#define ANNOTATE(n) asm volatile ("1: nop\n\t" \
    ".pushsection .discard.annotate_insn,\"M\",@progbits,8\n\t" \
    ".long 1b - .\n\t.long " #n "\n\t.popsection" ::: "memory")
static inline void leave_region(void) { ANNOTATE(4); observed+=2; }
static inline void enter_region(void) { observed+=3; ANNOTATE(3); }
__attribute__((section(".noinstr.text"))) unsigned region(unsigned x, int skip) {
    ANNOTATE(3);
    if (!skip) leave_region();
    if (!skip) enter_region();
    ANNOTATE(4);
    return x+observed;
}
// A dead successor must disappear, but an asm-goto edge around a
// non-returning call still reaches its C label with the original argument.
extern void impossible(void);
void terminal(void) __attribute__((__noreturn__));
void terminal(void) { __builtin_trap(); }
_Noreturn void terminate_c11(void) { __builtin_trap(); }
static __attribute__((noinline)) void fatal(void) {
    asm volatile ("incl %0" : "+m"(observed));
    terminal();
    impossible();
}
static __attribute__((noinline)) void trap_loop(void) {
    do { asm volatile ("1: ud2\n\t.pushsection .discard.test,\"\"\n\t.long 1b-.\n\t.popsection"); } while (0);
    __builtin_unreachable();
}
unsigned recover(unsigned x) {
    asm goto ("testl %0,%0; jnz %l1" :: "r"(x) : "cc" : resume);
    fatal();
    impossible();
resume:
    if (x==99) { terminate_c11(); impossible(); }
    if (x==101) { trap_loop(); impossible(); }
    return x+9;
}
int main(void) {
    unsigned v=seed;
    if (extract(v++,0x1f00)!=30 || v!=seed+1) return 1;
    if (extract(v,0xf0)!=15 || extract(v,0x80000000u)!=1) return 2;
    if (insert(v,0xff00)!=(v&255)*256) return 3;
    if (checked_path(v)!=v*3+8 || observed) return 4;
    if (conditional(v,1)!=v*3 || observed!=1) return 5;
    if (region(v,1)!=v+1 || region(v,0)!=v+6 || observed!=6) return 6;
    if (recover(v)!=v+9) return 7;
    return 0;
}
#endif
