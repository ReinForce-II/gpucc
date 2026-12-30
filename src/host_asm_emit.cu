#include "host_asm_emit.hpp"

namespace host_asm {

static inline void append_sym_name_of(std::string& dst, const TuAsmInput& ti, uint32_t sid) {
    if (sid >= ti.syms.size()) { dst.append("__gpucc_unk"); return; }
    const GasSymbol& s = ti.syms[sid];
    auto app_off = [&](uint32_t off, uint32_t len) {
        if (off & 0x80000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (o + len <= ti.synth_names.size()) { dst.append(ti.synth_names.data() + o, len); return; }
        }
        if (off & 0x40000000u) {
            uint32_t o = off & 0x3FFFFFFFu;
            if (ti.pch_src && o + len <= ti.pch_src->size()) { dst.append(ti.pch_src->data() + o, len); return; }
        }
        if (off >= ti.pp_off && (uint64_t)(off - ti.pp_off) + len <= ti.source_size())
            dst.append(ti.source() + (off - ti.pp_off), len);
    };
    if (s.asm_name_len > 0) { app_off(s.asm_name_off, s.asm_name_len); return; }
    app_off(s.name_off, s.name_len);
}

static inline std::string sym_name_of(const TuAsmInput& ti, uint32_t sid) {
    std::string r;
    append_sym_name_of(r, ti, sid);
    return r;
}

static inline void append_reloc_target_expr(std::string& dst, const TuAsmInput& ti, const RelocRec& rr) {
    int64_t add = rr.addend;
    if (rr.target_kind == REL_SYM) {
        append_sym_name_of(dst, ti, rr.target_id);
    } else if (rr.target_kind == REL_RODATA) {
        dst.append(".Lrodata_base"); add += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_DATA) {
        dst.append(".Ldata_base"); add += (int64_t)rr.target_id;
    } else if (rr.target_kind == REL_BSS) {
        dst.append(".Lbss_base"); add += (int64_t)rr.target_id;
    } else {
        dst.push_back('0');
    }
    if (add > 0) { dst.push_back('+'); app_i64(dst, add); }
    else if (add < 0) { app_i64(dst, add); }
}

static inline void emit_data_section_body(
    std::string& out, const TuAsmInput& ti,
    const uint8_t* buf, uint32_t buf_len,
    std::vector<std::pair<uint32_t, uint32_t>>& labels,
    std::vector<RelocRec>& rels)
{
    std::sort(labels.begin(), labels.end());
    std::sort(rels.begin(), rels.end(), [](const RelocRec& a, const RelocRec& b) { return a.offset < b.offset; });
    size_t li = 0, ri = 0;
    uint32_t cur = 0;
    auto flush_labels_at = [&](uint32_t off) {
        while (li < labels.size() && labels[li].first <= off) {
            uint32_t sid = labels[li++].second;
            const GasSymbol& s = ti.syms[sid];
            std::string nm = sym_name_of(ti, sid);
            if (s.linkage == LINK_GLOBAL) {
                out.append(s.is_weak ? "\t.weak " : "\t.globl ");
                out.append(nm); out.push_back('\n');
            }
            out.append("\t.type ", 7); out.append(nm); out.append(", @object\n", 10);
            if (s.size != UINT64_MAX) {
                out.append("\t.size "); out.append(nm); out.append(", ");
                app_u64(out, s.size); out.push_back('\n');
            }
            out.append(nm); out.append(":\n", 2);
        }
    };
    while (cur < buf_len || li < labels.size() || ri < rels.size()) {
        uint32_t next_l = (li < labels.size()) ? labels[li].first : UINT32_MAX;
        uint32_t next_r = (ri < rels.size()) ? rels[ri].offset : UINT32_MAX;
        uint32_t stop = buf_len;
        if (next_l < stop) stop = next_l;
        if (next_r < stop) stop = next_r;
        if (stop > cur && buf) { emit_bytes_gas(out, buf + cur, stop - cur); cur = stop; }
        else if (stop > cur && !buf) { out.append("\t.zero ", 7); app_u64(out, stop - cur); out.push_back('\n'); cur = stop; }
        if (next_l <= cur && li < labels.size()) { flush_labels_at(cur); continue; }
        if (next_r <= cur && ri < rels.size()) {
            const RelocRec& rr = rels[ri++];
            if (rr.offset < cur) continue;
            uint32_t rsz = (rr.type == R_X86_64_64) ? 8u : 4u;
            out.append((rsz == 8) ? "\t.quad " : "\t.long ", 7);
            append_reloc_target_expr(out, ti, rr);
            if (rr.type == R_X86_64_PC32) out.append(" - .");
            out.push_back('\n');
            cur += rsz; continue;
        }
        if (cur >= buf_len) { flush_labels_at(UINT32_MAX); break; }
    }
}

std::string serialize_tu_to_gas(const TuAsmInput& ti) {
    std::string out;
    out.reserve(65536);

    for (const auto& s : ti.syms) {
        if (s.is_weak && !s.is_defined && !s.is_alias) {
            out.append("\t.weak "); append_sym_name_of(out, ti, (uint32_t)(&s - ti.syms.data()));
            out.push_back('\n');
        }
    }
    for (auto& ta : ti.top_asms) {
        if (ta.first + ta.second <= ti.asm_text.size()) {
            out.append(ti.asm_text.data() + ta.first, ta.second);
            out.push_back('\n');
        }
    }
    if (!ti.rodata.empty()) {
        std::vector<std::pair<uint32_t, uint32_t>> labels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const GasSymbol& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_RODATA)
                labels.push_back({(uint32_t)s.val, i});
        }
        std::vector<RelocRec> rels;
        out.append("\t.section .rodata,\"a\",@progbits\n\t.p2align 4\n.Lrodata_base:\n__gpucc_rodata:\n");
        emit_data_section_body(out, ti, ti.rodata.data(), (uint32_t)ti.rodata.size(), labels, rels);
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> dlabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const GasSymbol& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_DATA)
                dlabels.push_back({(uint32_t)s.val, i});
        }
        std::vector<RelocRec> drels;
        for (const auto& rr : ti.data_relocs) if (rr.src_sec < SEC_FIRST_CUSTOM) drels.push_back(rr);
        if (!ti.data.empty() || !dlabels.empty()) {
            out.append("\t.section .data,\"aw\",@progbits\n\t.p2align 4\n.Ldata_base:\n");
            emit_data_section_body(out, ti, ti.data.data(), (uint32_t)ti.data.size(), dlabels, drels);
        }
    }
    {
        std::vector<std::pair<uint32_t, uint32_t>> blabels;
        for (uint32_t i = 0; i < ti.syms.size(); i++) {
            const GasSymbol& s = ti.syms[i];
            if (s.kind == SYM_VAR && s.is_defined && !s.is_alias && s.linkage != LINK_LOCAL && s.section == SEC_BSS)
                blabels.push_back({(uint32_t)s.val, i});
        }
        if (ti.bss_size > 0 || !blabels.empty()) {
            out.append("\t.section .bss,\"aw\",@nobits\n\t.p2align 4\n.Lbss_base:\n");
            std::vector<RelocRec> empty_r;
            emit_data_section_body(out, ti, nullptr, ti.bss_size, blabels, empty_r);
        }
    }
    auto str_from_off = [&](uint32_t off, uint32_t len) -> std::string {
        if (off & 0x80000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (so + len <= ti.synth_names.size()) return std::string(ti.synth_names.data() + so, len);
            return "";
        }
        if (off & 0x40000000u) {
            uint32_t so = off & 0x3FFFFFFFu;
            if (ti.pch_src && so + len <= ti.pch_src->size()) return std::string(ti.pch_src->data() + so, len);
            return "";
        }
        if (off < ti.pp_off || (uint64_t)(off - ti.pp_off) + len > ti.source_size()) return {};
        return std::string(ti.source() + (off - ti.pp_off), len);
    };
    for (uint32_t c = 0; c < ti.custom_secs.size(); c++) {
        const CustomSecRec& cs = ti.custom_secs[c];
        if (cs.is_exec) continue;
        std::string sname = str_from_off(cs.name_off, cs.name_len);
        out.append("\t.section "); out.append(sname); out.append(",\"");
        out.append(cs.is_write ? "aw" : "a"); out.append("\",");
        out.append(cs.is_nobits ? "@nobits\n" : "@progbits\n");
        out.append("\t.balign "); app_u64(out, cs.align ? cs.align : 1u); out.push_back('\n');

        std::vector<uint8_t> sec_buf;
        std::vector<std::pair<uint32_t, uint32_t>> clabels;
        std::vector<RelocRec> crels;
        std::vector<CustomDataItem> my_items;
        uint32_t off = 0;
        for (auto it : ti.cdata_items) {
            if (it.sec_idx != c) continue;
            uint32_t ial = it.align ? it.align : 1u;
            off = (off + ial - 1u) & ~(ial - 1u);
            it.sec_off = off;
            my_items.push_back(it);
            clabels.push_back({off, it.sym_id});
            off += it.size;
        }
        if (!cs.is_nobits) {
            sec_buf.assign(off, 0);
            for (const auto& it : my_items) {
                if (it.data_off != UINT32_MAX && it.data_off + it.size <= ti.data.size())
                    memcpy(sec_buf.data() + it.sec_off, ti.data.data() + it.data_off, it.size);
            }
            for (auto rr : ti.data_relocs) {
                if (rr.src_sec == SEC_FIRST_CUSTOM + c) {
                    for (const auto& it : my_items) {
                        if (it.data_off != UINT32_MAX && rr.offset >= it.data_off && rr.offset < it.data_off + it.size) {
                            rr.offset = it.sec_off + (rr.offset - it.data_off); break;
                        }
                    }
                    crels.push_back(rr);
                }
            }
        }
        emit_data_section_body(out, ti, cs.is_nobits ? nullptr : sec_buf.data(), off, clabels, crels);
    }

    auto app_full_sym = [&](std::string& dst, uint64_t sid) { append_sym_name_of(dst, ti, (uint32_t)sid); };
    auto app_full_rel = [&](std::string& dst, const IrOp& o) {
        RelocRec rr{0, (uint32_t)o.imm, (int32_t)o.aux, R_X86_64_PC32, o.r2, 0, 0};
        append_reloc_target_expr(dst, ti, rr);
    };
    auto app_full_clbl = [&](std::string& dst, uint64_t imm) {
        dst.append(str_from_off((uint32_t)(imm & 0xFFFFFFFFULL), (uint32_t)(imm >> 32)));
    };
    auto app_full_asm = [&](std::string& dst, uint64_t imm) {
        uint32_t aoff = (uint32_t)(imm & 0xFFFFFFFFULL), alen = (uint32_t)(imm >> 32);
        if (aoff + alen <= ti.asm_text.size()) dst.append(ti.asm_text.data() + aoff, alen);
    };

    for (size_t j = 0; j < ti.jobs.size(); j++) {
        const FuncJob& fj = ti.jobs[j];
        if (fj.func_flags & 16u) continue;
        const GasSymbol& fs = ti.syms[fj.sym_id];
        const IrFuncMeta& fm = ti.metas[j];
        if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ti.custom_secs.size()) {
            const CustomSecRec& cs = ti.custom_secs[fs.section - SEC_FIRST_CUSTOM];
            out.append("\t.section "); out.append(str_from_off(cs.name_off, cs.name_len)); out.append(",\"ax\",@progbits\n");
        } else {
            out.append("\t.section .text,\"ax\",@progbits\n");
        }
        out.append("\t.p2align 4\n");
        std::string fnm = sym_name_of(ti, fj.sym_id);
        if (fs.linkage == LINK_GLOBAL) {
            out.append(fs.is_weak ? "\t.weak " : "\t.globl ");
            out.append(fnm); out.push_back('\n');
        }
        out.append("\t.type "); out.append(fnm); out.append(", @function\n");
        if (ti.compile_flags & CF_PAD16) {
            out.append("\t.pushsection __patchable_function_entries,\"awo\",@progbits,");
            out.append(fnm); out.append("\n\t.balign 8\n\t.quad 989f\n\t.popsection\n989:\n\t.fill 16,1,0x90\n");
        }
        out.append(fnm); out.append(":\n");
        if ((ti.compile_flags & CF_IBT) && !fs.no_cf_check) out.append("\tendbr64\n");
        uint32_t flags = ti.compile_flags;
        if (fs.no_stack_protector) flags &= ~CF_STACK_GUARD;
        emit_ir_func_body(
            out, fj.sym_id, flags, fm.used_callee_mask, fm.callee_save_base,
            ti.all_ops.data() + ti.func_op_offs[j], fm.ir_len,
            app_full_sym, app_full_rel, app_full_clbl, app_full_asm);
        out.append(".Lir_"); app_u64(out, fj.sym_id); out.append("_end:\n\t.size ");
        out.append(fnm); out.append(", .-"); out.append(fnm); out.push_back('\n');
    }

    for (uint32_t i = 0; i < ti.syms.size(); i++) {
        const GasSymbol& s = ti.syms[i];
        if (!s.is_alias || s.alias_len == 0) continue;
        std::string nm = sym_name_of(ti, i);
        std::string tgt = str_from_off(s.alias_off, s.alias_len);
        if (s.linkage == LINK_GLOBAL) {
            out.append(s.is_weak ? "\t.weak " : "\t.globl ");
            out.append(nm); out.push_back('\n');
        }
        out.append("\t.set "); out.append(nm); out.append(", "); out.append(tgt); out.push_back('\n');
    }
    out.append("\t.section .note.GNU-stack,\"\",@progbits\n");
    return out;
}

} // namespace host_asm
