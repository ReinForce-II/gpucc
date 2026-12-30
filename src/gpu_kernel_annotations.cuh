#pragma once

// Linux __ASM_ANNOTATE emits pairs of .long (relative label, type) in a
// mergeable .discard.annotate_insn section. Only ANNOTYPE_INSTR_BEGIN/END
// change the instrumentation depth; other annotations can use the same nop.
__device__ inline int instrumentation_delta(const char* s,unsigned n) {
    unsigned field=0;
    int delta=0;
    for (unsigned i=0;i<n;) {
        unsigned end=i;
        while (end<n && s[end]!='\n' && s[end]!=';') ++end;
        unsigned next=end+1;
        while (i<end && is_space_ch(s[i])) ++i;
        unsigned op=i;
        while (i<end && !is_space_ch(s[i])) ++i;
        unsigned len=i-op;
        while (i<end && is_space_ch(s[i])) ++i;
        unsigned arg=i;
        while (i<end && s[i]!=',' && !is_space_ch(s[i])) ++i;
        if (dev_streq_cstr(s+op,len,".pushsection")) {
            field=dev_streq_cstr(s+arg,i-arg,".discard.annotate_insn") ? 1 : 0;
        } else if (field && dev_streq_cstr(s+op,len,".popsection")) field=0;
        else if (field && dev_streq_cstr(s+op,len,".long")) {
            if (field==2 && i==arg+1) delta+=(s[arg]=='3')-(s[arg]=='4');
            field=3-field;
        }
        i=next;
    }
    return delta;
}
