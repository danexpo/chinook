#!/usr/bin/env python3
"""Generate fn/model/placement_flash_next_coder.cpp for Qwen3.8-Flash-Next Coder (256-expert IQ1_M + 512-expert MTP)."""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        for cand in [
            Path(__file__).resolve().parents[2] / "gguf-py",
            Path(__file__).resolve().parents[4] / "llama.cpp" / "src-qwen4" / "gguf-py",
        ]:
            if (cand / "gguf").is_dir():
                sys.path.insert(0, str(cand))
                import gguf  # type: ignore
                return gguf
        raise


FORMATS = {
    'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q8_0': (32, 34), 'Q2_0': (64, 18), 'IQ4_NL': (32, 18),
    'IQ4_XS': (256, 136), 'IQ3_S': (256, 110), 'IQ3_XXS': (256, 98), 'IQ2_XXS': (256, 66), 'IQ2_XS': (256, 74),
    'IQ2_S': (256, 82), 'Q4_K': (256, 144), 'Q5_K': (256, 176), 'Q6_K': (256, 210),
}

D = 2560
OWN = 1280
STREAMS = 4
N_LAYER = 48
DRAFT_LAYER = 48
QSA_LAYERS = [l for l in range(N_LAYER) if l % 4 == 3]


def streams(r):
    return [(s * D + r * OWN, OWN) for s in range(STREAMS)]


def half(n, r):
    return [(r * (n // 2), n // 2)]


def gdn_qkv_rows(r):
    # Q groups 8r..8r+7 (1024), K groups 8r..8r+7 (1024), V heads 16m+8r..16m+8r+7 (m=0,1,2; 3072)
    return [(r * 1024, 1024), (2048 + r * 1024, 1024)] + [(4096 + (16 * m + 8 * r) * 128, 1024) for m in range(3)]


def gdn_v_rows(r, width=128):
    return [((16 * m + 8 * r) * width, 8 * width) for m in range(3)]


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


def read_gguf_formats(gguf_dir: str):
    gguf = _import_gguf()
    info = {}
    paths = sorted(glob.glob(os.path.join(gguf_dir, "*.gguf")))
    assert paths, f"No .gguf files in {gguf_dir}"
    for p in paths:
        r = gguf.GGUFReader(p)
        for t in r.tensors:
            ne = [int(x) for x in t.shape]
            while len(ne) < 3:
                ne.append(1)
            info[t.name] = (t.tensor_type.name, ne)
    return info


def build_inventory(src_info):
    items = []

    def src_fmt(name: str, force_q8: bool = False):
        fmt, ne = src_info[name]
        if force_q8:
            fmt = 'Q8_0'
        return fmt, ne

    def add(comp_key, role, layer, name, fmt, ne):
        blk, tsz = FORMATS[fmt]
        assert ne[0] % blk == 0, f"{name}: ne[0]={ne[0]} not divisible by {blk} ({fmt})"
        stored = ne[2] * ne[1] * (ne[0] // blk) * tsz
        items.append((comp_key, role, layer, name, fmt, ne, stored))

    def add_src(comp_key, role, layer, name, force_q8: bool = False):
        fmt, ne = src_fmt(name, force_q8=force_q8)
        add(comp_key, role, layer, name, fmt, ne)

    add_src('global:VLog', 'VLog', -1, 'output.weight')
    add_src('global:HeadHCDown', 'HeadHCDown', -1, 'output_hc_down.weight')
    add_src('global:HeadHCDown', 'HeadHCDown', -1, 'output_hc_norm.weight')
    add_src('global:HeadHCUp', 'HeadHCUp', -1, 'output_hc_up.weight')
    add_src('global:Embedding', 'Embedding', -1, 'token_embd.weight')
    add_src('global:Embedding', 'Embedding', -1, 'per_layer_token_embd.weight')

    for l in range(N_LAYER):
        pfx = f'L{l:02d}'
        is_qsa = (l % 4 == 3)
        if not is_qsa:
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.attn_qkv.weight')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.attn_gate.weight')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_alpha.weight')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_beta.weight')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_conv1d.weight')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_a')
            add_src(f'{pfx}:GProj', 'GProj', l, f'blk.{l}.ssm_dt.bias')
            add_src(f'{pfx}:GRec', 'GRec', l, f'blk.{l}.ssm_norm.weight')
            add_src(f'{pfx}:GOut', 'GOut', l, f'blk.{l}.ssm_out.weight')
        else:
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_v.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q_norm.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k_norm.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_proj.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_proj.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_norm.weight')
            add_src(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_norm.weight')
            add_src(f'{pfx}:QOut', 'QOut', l, f'blk.{l}.attn_output.weight')

        if l == 1:
            add_src(f'{pfx}:EReady', 'EReady', l, f'blk.{l}.ple_conv1d.weight')
            add_src(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_key.weight')
            add_src(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_value.weight')
            add_src(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_key.weight')
            add_src(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_query.weight')
            add_src(f'{pfx}:EPle', 'EPle', l, f'blk.{l}.ple_norm_conv.weight')

        add_src(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp.weight')
        add_src(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp_shexp.weight')

        # Routed experts: L47 IQ4_XS gate/up is converted losslessly to Q8_0 at load time by loader.cpp.
        ge_fmt, ge_ne = src_info[f'blk.{l}.ffn_gate_exps.weight']
        ue_fmt, ue_ne = src_info[f'blk.{l}.ffn_up_exps.weight']
        if ge_fmt == 'IQ4_XS':
            ge_fmt = 'Q8_0'
        if ue_fmt == 'IQ4_XS':
            ue_fmt = 'Q8_0'
        add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_gate_exps.weight', ge_fmt, ge_ne)
        add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_up_exps.weight', ue_fmt, ue_ne)
        add_src(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_down_exps.weight')

        # Shared expert gate/up: placed as Q8_0 so loader.cpp converts heterogeneous K/IQ4_XS shexp to Q8_0.
        add_src(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_gate_shexp.weight', force_q8=True)
        add_src(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_up_shexp.weight', force_q8=True)
        add_src(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_down_shexp.weight')

        add_src(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_down.weight')
        add_src(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_inject.weight')
        add_src(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_norm.weight')
        add_src(f'{pfx}:AttentionHCUp', 'AttentionHCUp', l, f'blk.{l}.hc_attn_up.weight')
        add_src(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_down.weight')
        add_src(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_inject.weight')
        add_src(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_norm.weight')
        add_src(f'{pfx}:ExpertHCUp', 'ExpertHCUp', l, f'blk.{l}.hc_ffn_up.weight')

    # Draft block blk.48.* (512 experts; placed Q8_0 so Q8_0 and Q2_0 drafts both work via resolve_draft_expert)
    l = DRAFT_LAYER
    pfx = f'L{l:02d}'
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.eh_proj.weight', 'Q8_0', [5120, 2560, 1])
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.enorm.weight', 'F32', [2560, 1, 1])
    add(f'{pfx}:DraftIn', 'DraftIn', l, f'blk.{l}.nextn.hnorm.weight', 'F32', [10240, 1, 1])
    add(f'{pfx}:DraftHeadHCDown', 'DraftHeadHCDown', l, f'blk.{l}.nextn.hc_head_down.weight', 'Q8_0', [10240, 320, 1])
    add(f'{pfx}:DraftHeadHCDown', 'DraftHeadHCDown', l, f'blk.{l}.nextn.hc_head_norm.weight', 'F32', [10240, 1, 1])
    add(f'{pfx}:DraftHeadHCUp', 'DraftHeadHCUp', l, f'blk.{l}.nextn.hc_head_up.weight', 'Q8_0', [320, 10240, 1])

    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q.weight', 'Q8_0', [2560, 12288, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k.weight', 'Q8_0', [2560, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_v.weight', 'Q8_0', [2560, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_q_norm.weight', 'F32', [256, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.attn_k_norm.weight', 'F32', [256, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_proj.weight', 'BF16', [2560, 512, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_proj.weight', 'BF16', [2560, 128, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.q_norm.weight', 'F32', [128, 1, 1])
    add(f'{pfx}:QBuild', 'QBuild', l, f'blk.{l}.indexer.k_norm.weight', 'F32', [128, 1, 1])
    add(f'{pfx}:QOut', 'QOut', l, f'blk.{l}.attn_output.weight', 'Q8_0', [6144, 2560, 1])

    add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp.weight', 'F32', [2560, 512, 1])
    add(f'{pfx}:FRoute', 'FRoute', l, f'blk.{l}.ffn_gate_inp_shexp.weight', 'F32', [2560, 1, 1])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_gate_exps.weight', 'Q8_0', [2560, 640, 512])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_up_exps.weight', 'Q8_0', [2560, 640, 512])
    add(f'{pfx}:FRunRouted', 'FRunRouted', l, f'blk.{l}.ffn_down_exps.weight', 'Q8_0', [640, 2560, 512])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_gate_shexp.weight', 'Q8_0', [2560, 640, 1])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_up_shexp.weight', 'Q8_0', [2560, 640, 1])
    add(f'{pfx}:FRunShared', 'FRunShared', l, f'blk.{l}.ffn_down_shexp.weight', 'Q8_0', [640, 2560, 1])

    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_down.weight', 'Q8_0', [10240, 320, 1])
    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_inject.weight', 'Q8_0', [10240, 4, 1])
    add(f'{pfx}:AttentionHCDown', 'AttentionHCDown', l, f'blk.{l}.hc_attn_norm.weight', 'F32', [10240, 1, 1])
    add(f'{pfx}:AttentionHCUp', 'AttentionHCUp', l, f'blk.{l}.hc_attn_up.weight', 'Q8_0', [320, 10240, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_down.weight', 'Q8_0', [10240, 320, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_inject.weight', 'Q8_0', [10240, 4, 1])
    add(f'{pfx}:ExpertHCDown', 'ExpertHCDown', l, f'blk.{l}.hc_ffn_norm.weight', 'F32', [10240, 1, 1])
    add(f'{pfx}:ExpertHCUp', 'ExpertHCUp', l, f'blk.{l}.hc_ffn_up.weight', 'Q8_0', [320, 10240, 1])

    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gguf-dir', required=True, help='Directory containing coder-IQ1_M GGUF shards')
    a = ap.parse_args()

    src_info = read_gguf_formats(a.gguf_dir)
    items = build_inventory(src_info)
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
    c = [
        '// GENERATED by fn/tools/gen_placement_fn_coder.py for Qwen3.8-Flash-Next Coder (256-expert IQ1_M + 512-expert MTP).',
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

    out_path = os.path.join(out_dir, 'placement_flash_next_coder.cpp')
    with open(out_path, 'w') as f:
        f.write('\n'.join(c))
    print(f'Wrote {out_path}')
    print(f'n_tensors = {len(rows_out)}')
    print(f'n_components = {len(comp_list)}')
    print(f'n_regions = {n_regions}')
    print(f'n_ranges = {len(ranges)}')
    print(f'weight_card_bytes = {{{totals[0]}, {totals[1]}}} ({totals[0]/2**30:.3f} / {totals[1]/2**30:.3f} GiB with Q8_0 draft; ~{(totals[0]-983040000)/2**30:.3f} GiB with Q2_0 draft)')


if __name__ == '__main__':
    main()
