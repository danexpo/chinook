#!/usr/bin/env python3
"""Generate fn/model/placement.{h,cpp} for Qwen4-35B-A3B (UD-Q8_K_XL + MTP Q8_0)."""
import os

FORMATS = {
    'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34), 'Q2_0': (64, 18), 'IQ4_NL': (32, 18),
    'IQ4_XS': (256, 136), 'IQ3_S': (256, 110), 'IQ3_XXS': (256, 98), 'IQ2_XXS': (256, 66), 'IQ2_XS': (256, 74),
    'IQ2_S': (256, 82), 'Q4_K': (256, 144), 'Q5_K': (256, 176), 'Q6_K': (256, 210),
}

D = 2048
OWN = 1024
STREAMS = 4
N_LAYER = 40
DRAFT_LAYER = 40
QSA_LAYERS = [l for l in range(N_LAYER) if l % 4 == 3]

def streams(r):
    return [(s * D + r * OWN, OWN) for s in range(STREAMS)]

def half(n, r):
    return [(r * (n // 2), n // 2)]

def gdn_qkv_rows(r):
    # Q groups 8r..8r+7 (1024), K groups 8r..8r+7 (1024), V heads 16m+8r..16m+8r+7 (m=0,1; 2048)
    return [(r * 1024, 1024), (2048 + r * 1024, 1024)] + [(4096 + (16 * m + 8 * r) * 128, 1024) for m in range(2)]

def gdn_v_rows(r, width=128):
    return [((16 * m + 8 * r) * width, 8 * width) for m in range(2)]

def full(n):
    return [(0, n)]

def rule(name, ne, r):
    ne0, ne1 = ne[0], ne[1]
    if name.startswith('blk.'):
        layer = int(name.split('.')[1])
        key = name.split('.', 2)[2]
    else:
        layer, key = None, name
    draft = layer == DRAFT_LAYER

    def whole_on(owner):
        return (full(ne1), full(ne0), 'gguf') if r == owner else (None, None, 'gguf')

    if key == 'output.weight':
        return half(ne1, r), full(ne0), 'gguf'
    if key == 'token_embd.weight':
        return full(ne1), half(ne0, r), 'gguf'
    if key == 'output_hc_down.weight':
        return full(ne1), streams(r), 'hc_down'
    if key == 'output_hc_norm.weight':
        return full(ne1), streams(r), 'gguf'
    if key == 'output_hc_up.weight':
        return streams(r), full(ne0), 'hc_up'
    if key == 'per_layer_token_embd.weight':
        return None, None, 'host'

    if key in ('ffn_gate_inp.weight', 'ffn_gate_inp_shexp.weight'):
        return full(ne1), full(ne0), 'gguf'
    if key.startswith('indexer.'):
        return whole_on(0 if draft else QSA_LAYERS.index(layer) % 2)
    if key in ('ssm_norm.weight', 'attn_q_norm.weight', 'attn_k_norm.weight'):
        return full(ne1), full(ne0), 'gguf'

    if key in ('ffn_gate_exps.weight', 'ffn_up_exps.weight'):
        return half(ne1, r), full(ne0), 'ex1_gate' if key.startswith('ffn_gate') else 'ex1_up'
    if key == 'ffn_down_exps.weight':
        return full(ne1), half(ne0, r), 'ex1_down'
    if key in ('ffn_gate_shexp.weight', 'ffn_up_shexp.weight'):
        return half(ne1, r), full(ne0), 'gguf'
    if key == 'ffn_down_shexp.weight':
        return full(ne1), half(ne0, r), 'gguf'

    if key in ('hc_attn_down.weight', 'hc_ffn_down.weight', 'nextn.hc_head_down.weight'):
        return full(ne1), streams(r), 'hc_down'
    if key in ('hc_attn_inject.weight', 'hc_ffn_inject.weight'):
        return full(ne1), streams(r), 'hc_inject'
    if key in ('hc_attn_up.weight', 'hc_ffn_up.weight', 'nextn.hc_head_up.weight'):
        return streams(r), full(ne0), 'hc_up'
    if key in ('hc_attn_norm.weight', 'hc_ffn_norm.weight', 'nextn.hc_head_norm.weight', 'nextn.hnorm.weight'):
        return full(ne1), streams(r), 'gguf'

    if key == 'attn_qkv.weight':
        return gdn_qkv_rows(r), full(ne0), 'gguf'
    if key == 'attn_gate.weight':
        return gdn_v_rows(r), full(ne0), 'gguf'
    if key in ('ssm_alpha.weight', 'ssm_beta.weight'):
        return gdn_v_rows(r, 1), full(ne0), 'gguf'
    if key in ('ssm_a', 'ssm_dt.bias'):
        return full(ne1), gdn_v_rows(r, 1), 'gguf'
    if key == 'ssm_conv1d.weight':
        return gdn_qkv_rows(r), full(ne0), 'gguf'
    if key == 'ssm_out.weight':
        return full(ne1), gdn_v_rows(r), 'gguf'

    if key in ('attn_q.weight', 'attn_k.weight', 'attn_v.weight'):
        return half(ne1, r), full(ne0), 'gguf'
    if key == 'attn_output.weight':
        return full(ne1), half(ne0, r), 'gguf'

    if key in ('ple_key.weight', 'ple_conv1d.weight'):
        return streams(r), full(ne0), 'gguf'
    if key == 'ple_value.weight':
        return half(ne1, r), full(ne0), 'gguf'
    if key in ('ple_norm_key.weight', 'ple_norm_query.weight', 'ple_norm_conv.weight'):
        return full(ne1), streams(r), 'gguf'

    if key == 'nextn.eh_proj.weight':
        return half(ne1, r), full(ne0), 'gguf'
    if key == 'nextn.enorm.weight':
        return full(ne1), half(ne0, r), 'gguf'

    raise SystemExit(f'no rule for {name}')

def slice_bytes(rows, cols, ne2, fmt):
    if rows is None:
        return 0
    blk, tsz = FORMATS[fmt]
    col_elems = sum(c for _, c in cols)
    for f, c in cols:
        assert f % blk == 0 and c % blk == 0, f'unaligned {f},{c} for {fmt}'
    row_elems = sum(c for _, c in rows)
    return ne2 * row_elems * (col_elems // blk) * tsz

def build_inventory():
    items = []
    def add(comp_key, role, layer, name, fmt, ne):
        blk, tsz = FORMATS[fmt]
        assert ne[0] % blk == 0
        stored = ne[2] * ne[1] * (ne[0] // blk) * tsz
        items.append((comp_key, role, layer, name, fmt, ne, stored))

    add('global:VLog', 'VLog', -1, 'output.weight', 'Q8_0', [2048, 248320, 1])
    add('global:HeadHCDown', 'HeadHCDown', -1, 'output_hc_down.weight', 'Q8_0', [8192, 256, 1])
    add('global:HeadHCDown', 'HeadHCDown', -1, 'output_hc_norm.weight', 'F32', [8192, 1, 1])
    add('global:HeadHCUp', 'HeadHCUp', -1, 'output_hc_up.weight', 'Q8_0', [256, 8192, 1])
    add('global:Embedding', 'Embedding', -1, 'token_embd.weight', 'Q8_0', [2048, 248320, 1])
    add('global:Embedding', 'Embedding', -1, 'per_layer_token_embd.weight', 'Q8_0', [128, 160003584, 1])

    for l in range(N_LAYER):
        pfx = f'L{l:02d}'
        is_qsa = (l % 4 == 3)
        if not is_qsa:
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.attn_qkv.weight', 'Q8_0', [2048, 8192, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.attn_gate.weight', 'Q8_0', [2048, 4096, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_alpha.weight', 'BF16', [2048, 32, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_beta.weight', 'BF16', [2048, 32, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_conv1d.weight', 'F32', [4, 8192, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_a', 'F32', [32, 1, 1])
            add(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_dt.bias', 'F32', [32, 1, 1])
            add(f'{pfx}:GRec', 'GRec', l, f'blk.{l}.ssm_norm.weight', 'F32', [128, 1, 1])
            add(f'{pfx}:GOut', 'GOut', l, f'blk.{l}.ssm_out.weight', 'Q8_0', [4096, 2048, 1])
        else:
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q.weight', 'Q8_0', [2048, 8192, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k.weight', 'Q8_0', [2048, 512, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_v.weight', 'Q8_0', [2048, 512, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q_norm.weight', 'F32', [256, 1, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k_norm.weight', 'F32', [256, 1, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_proj.weight', 'BF16', [2048, 512, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_proj.weight', 'BF16', [2048, 128, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_norm.weight', 'F32', [128, 1, 1])
            add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_norm.weight', 'F32', [128, 1, 1])
            add(f'{pfx}:QOut', 'QOut', l, f'blk.{l}.attn_output.weight', 'Q8_0', [4096, 2048, 1])

        if l == 1:
            add(f'{pfx}:EReady', 'EReady', l, f'blk.{l}.ple_conv1d.weight', 'F16', [4, 8192, 1])
            add(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_key.weight', 'BF16', [2048, 8192, 1])
            add(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_value.weight', 'BF16', [2048, 2048, 1])
            add(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_key.weight', 'F32', [8192, 1, 1])
            add(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_query.weight', 'F32', [8192, 1, 1])
            add(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_conv.weight', 'F32', [8192, 1, 1])

        add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp.weight', 'BF16', [2048, 256, 1])
        add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp_shexp.weight', 'BF16', [2048, 1, 1])
        add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_gate_exps.weight', 'Q8_0', [2048, 512, 256])
        add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_up_exps.weight', 'Q8_0', [2048, 512, 256])
        add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_down_exps.weight', 'Q8_0', [512, 2048, 256])
        add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_gate_shexp.weight', 'Q8_0', [2048, 512, 1])
        add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_up_shexp.weight', 'Q8_0', [2048, 512, 1])
        add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_down_shexp.weight', 'Q8_0', [512, 2048, 1])

        add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_down.weight', 'BF16', [8192, 256, 1])
        add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_inject.weight', 'BF16', [8192, 4, 1])
        add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_norm.weight', 'F32', [8192, 1, 1])
        add(f'{pfx}:AttentionHCUp', 'AttentionHCUp', l, f'blk.{l}.hc_attn_up.weight', 'BF16', [256, 8192, 1])
        add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_down.weight', 'BF16', [8192, 256, 1])
        add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_inject.weight', 'BF16', [8192, 4, 1])
        add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_norm.weight', 'F32', [8192, 1, 1])
        add(f'{pfx}:ExpertHCUp', 'ExpertHCUp', l, f'blk.{l}.hc_ffn_up.weight', 'BF16', [256, 8192, 1])

    l = DRAFT_LAYER
    pfx = f'L{l:02d}'
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.eh_proj.weight', 'Q8_0', [4096, 2048, 1])
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.enorm.weight', 'F32', [2048, 1, 1])
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.hnorm.weight', 'F32', [8192, 1, 1])
    add(f'{pfx}:DraftHeadHCDown', 'DraftHeadHCDown', l, f'blk.{l}.nextn.hc_head_down.weight', 'Q8_0', [8192, 256, 1])
    add(f'{pfx}:DraftHeadHCDown', 'DraftHeadHCDown', l, f'blk.{l}.nextn.hc_head_norm.weight', 'F32', [8192, 1, 1])
    add(f'{pfx}:DraftHeadHCUp', 'DraftHeadHCUp', l, f'blk.{l}.nextn.hc_head_up.weight', 'Q8_0', [256, 8192, 1])

    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q.weight', 'Q8_0', [2048, 8192, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k.weight', 'Q8_0', [2048, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_v.weight', 'Q8_0', [2048, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q_norm.weight', 'F32', [256, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k_norm.weight', 'F32', [256, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_proj.weight', 'BF16', [2048, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_proj.weight', 'BF16', [2048, 128, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_norm.weight', 'F32', [128, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_norm.weight', 'F32', [128, 1, 1])
    add(f'{pfx}:QOut', 'QOut', l, f'blk.{l}.attn_output.weight', 'Q8_0', [4096, 2048, 1])

    add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp.weight', 'F32', [2048, 256, 1])
    add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp_shexp.weight', 'F32', [2048, 1, 1])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_gate_exps.weight', 'Q8_0', [2048, 512, 256])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_up_exps.weight', 'Q8_0', [2048, 512, 256])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_down_exps.weight', 'Q8_0', [512, 2048, 256])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_gate_shexp.weight', 'Q8_0', [2048, 512, 1])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_up_shexp.weight', 'Q8_0', [2048, 512, 1])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_down_shexp.weight', 'Q8_0', [512, 2048, 1])

    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_down.weight', 'Q8_0', [8192, 256, 1])
    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_inject.weight', 'Q8_0', [8192, 4, 1])
    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_norm.weight', 'F32', [8192, 1, 1])
    add(f'{pfx}:AttentionHCUp', 'AttentionHCUp', l, f'blk.{l}.hc_attn_up.weight', 'Q8_0', [256, 8192, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_down.weight', 'Q8_0', [8192, 256, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_inject.weight', 'Q8_0', [8192, 4, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_norm.weight', 'F32', [8192, 1, 1])
    add(f'{pfx}:ExpertHCUp', 'ExpertHCUp', l, f'blk.{l}.hc_ffn_up.weight', 'Q8_0', [256, 8192, 1])

    return items

def main():
    items = build_inventory()
    comp_map = {}
    comp_list = []
    placed = []
    totals = [0, 0]

    for comp_key, role, layer, name, fmt, ne, stored in items:
        if comp_key not in comp_map:
            comp_map[comp_key] = len(comp_list)
            comp_list.append([comp_key, role, layer, [0, 0]])
        ci = comp_map[comp_key]
        cards = []
        lay = None
        for r in (0, 1):
            rows, cols, l_r = rule(name, ne, r)
            lay = l_r
            cb = slice_bytes(rows, cols, ne[2], fmt)
            cards.append((rows, cols, cb))
            comp_list[ci][3][r] += cb
            totals[r] += cb
        placed.append({'name': name, 'comp': ci, 'fmt': fmt, 'ne': ne, 'stored': stored, 'lay': lay, 'cards': cards})

    region_key_map = {}
    n_regions = 0
    ranges = []
    def intern_ranges(lst):
        if lst is None:
            return (0, 0)
        start = len(ranges)
        ranges.extend(lst)
        return (start, len(lst))

    rows_out = []
    for p in placed:
        lay = p['lay']
        name = p['name']
        if lay == 'host':
            reg = -1
        elif lay in ('hc_down', 'hc_inject'):
            rk = name.replace('_inject.weight', '_down.weight')
            if rk not in region_key_map:
                region_key_map[rk] = n_regions
                n_regions += 1
            reg = region_key_map[rk]
        elif lay in ('ex1_gate', 'ex1_up'):
            rk = name.replace('ffn_up_exps', 'ffn_gate_exps')
            if rk not in region_key_map:
                region_key_map[rk] = n_regions
                n_regions += 1
            reg = region_key_map[rk]
        else:
            reg = n_regions
            n_regions += 1
        card_out = []
        for rows, cols, cb in p['cards']:
            rf, rc = intern_ranges(rows)
            cf, cc = intern_ranges(cols)
            card_out.append((rf, rc, cf, cc, cb))
        rows_out.append((p, reg, card_out))

    out_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'model'))
    h = [
        '#pragma once',
        '// GENERATED by fn/tools/gen_placement_qwen4.py for Qwen4-35B-A3B (UD-Q8_K_XL + MTP Q8_0).',
        '#include <cstdint>',
        '',
        'namespace fn::model {',
        '',
        'enum class layout : int32_t {',
        '    gguf,',
        '    hc_down,',
        '    hc_inject,',
        '    hc_up,',
        '    ex1_gate,',
        '    ex1_up,',
        '    ex1_down,',
        '    host,',
        '};',
        '',
        'struct range {',
        '    int32_t first;',
        '    int32_t count;',
        '};',
        '',
        'struct card_place {',
        '    int32_t row_first, row_count;',
        '    int32_t col_first, col_count;',
        '    int64_t bytes;',
        '};',
        '',
        'struct tensor_place {',
        '    const char * name;',
        '    int32_t component;',
        '    const char * format;',
        '    int32_t block_elems;',
        '    int32_t block_bytes;',
        '    int64_t ne[3];',
        '    int64_t stored_bytes;',
        '    layout lay;',
        '    int32_t region;',
        '    card_place card[2];',
        '};',
        '',
        'struct component {',
        '    const char * key;',
        '    const char * role;',
        '    int32_t layer;',
        '    int64_t card_bytes[2];',
        '};',
        '',
        f'constexpr int32_t n_tensors = {len(rows_out)};',
        f'constexpr int32_t n_components = {len(comp_list)};',
        f'constexpr int32_t n_regions = {n_regions};',
        f'constexpr int32_t n_ranges = {len(ranges)};',
        f'constexpr int64_t weight_card_bytes[2] = {{{totals[0]}, {totals[1]}}};',
        '',
        'extern const tensor_place tensors[n_tensors];',
        'extern const component components[n_components];',
        'extern const range ranges[n_ranges];',
        '',
        '} // namespace fn::model',
        '',
    ]

    c = [
        '// GENERATED by fn/tools/gen_placement_qwen4.py for Qwen4-35B-A3B (UD-Q8_K_XL + MTP Q8_0).',
        '#include "fn/model/placement.h"',
        '',
        'namespace fn::model {',
        '',
        'const tensor_place tensors[n_tensors] = {',
    ]
    for p, reg, cards in rows_out:
        blk, tsz = FORMATS[p['fmt']]
        cs = ', '.join(f'{{{a}, {b}, {cf}, {cc}, {by}}}' for a, b, cf, cc, by in cards)
        c.append(f'    {{"{p["name"]}", {p["comp"]}, "{p["fmt"]}", {blk}, {tsz}, {{{p["ne"][0]}, {p["ne"][1]}, {p["ne"][2]}}}, {p["stored"]},')
        c.append(f'     layout::{p["lay"]}, {reg}, {{{cs}}}}},')
    c.append('};')
    c.append('')
    c.append('const component components[n_components] = {')
    for key, role, layer, cb in comp_list:
        c.append(f'    {{"{key}", "{role}", {layer}, {{{cb[0]}, {cb[1]}}}}},')
    c.append('};')
    c.append('')
    c.append('const range ranges[n_ranges] = {')
    line = '   '
    for a, b in ranges:
        item = f' {{{a}, {b}}},'
        if len(line) + len(item) > 116:
            c.append(line)
            line = '   '
        line += item
    if line.strip():
        c.append(line)
    c.append('};')
    c.append('')
    c.append('} // namespace fn::model')
    c.append('')

    with open(os.path.join(out_dir, 'placement.h'), 'w') as f:
        f.write('\n'.join(h))
    with open(os.path.join(out_dir, 'placement.cpp'), 'w') as f:
        f.write('\n'.join(c))
    print(f'PASS: {len(rows_out)} tensors, {len(comp_list)} components, {n_regions} regions; card bytes {totals[0]/2**30:.3f} / {totals[1]/2**30:.3f} GiB')

if __name__ == '__main__':
    main()
