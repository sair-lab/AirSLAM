#!/usr/bin/env python3
"""Merge the two PLNet stages (plnet_s0.onnx, plnet_s1.onnx) into one model (plnet.onnx).

The two stages were split because TensorRT cannot run the ONNX Unique operator: between them, the C++ code
(the former PLNet::wireframe_matcher) took the kept line candidates (NonZero of iskeep), de-duplicated their
junction index pairs and computed, for each kept candidate, the index of its unique pair (unique with
return_inverse). This script puts that step into the graph with operators TensorRT supports (>= 8.6, which
runs NonZero and other data-dependent shapes):

    keep   = NonZero(iskeep > 0)                         kept line candidates, ascending
    key    = min_idx[keep] * J + max_idx[keep]           J = number of junctions (300)
    occ    = ScatterElements(zeros(J*J), key, ones)      occupancy of each pair
    ukey   = NonZero(occ)                                unique pairs, ascending key
    pairs  = [ukey % J, ukey // J]                       same column order as the former C++ code
    inv    = (CumSum(occ) - 1)[key]                      unique index of each kept candidate

Stage 1 takes these three inputs as float and casts them to int64 right away. In the merged model the glue hands
them over as int64 and those casts become Identity, so that the indices (up to 3*128*128) never pass through a
float tensor that the builder could compute in FP16.

Stage 1 keeps, for each unique pair, the first of its line candidates (PyTorch: flip, then scatter_, whose
sequential writes leave the first candidate). TensorRT runs that ScatterElements on the GPU, where the writes to a
repeated index land in no defined order: a random candidate was kept, and its score decided whether the line was
detected (against onnxruntime, only about 60% of the lines of the former engines matched). The merged model uses
ScatterElements with reduction='min' instead (opset 18; a TensorRT plugin, see PLNet::build), which keeps the first
candidate whatever the order: the engine then gives the same lines as onnxruntime, and the same on every run.

The engine must be built for one input size (PLNet::build_engine: min = opt = max): with a dynamic input size
the TensorRT 10.8 builder (Myelin) fails on the stage-1 reshapes whose size depends on the number of lines.

The model also outputs scores_raw, the keypoint heat map before its non-maximum suppression (scores keeps only the
local maxima): PLNet::infer reads it for the sub-pixel refinement of the keypoints (plnet.subpixel).

The unique pairs come out sorted by key, whereas the former C++ code kept them in order of first appearance:
the detected lines are the same, only their order differs.

Node names get the prefixes s0/, glue/ and s1/ (stage-1 tensor names too, to keep them unique).

usage: merge_plnet_onnx.py [--s0 output/plnet_s0.onnx] [--s1 output/plnet_s1.onnx] [--out output/plnet.onnx]
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, version_converter

OUTPUTS = ['scores', 'descriptors', 'lines_adjusted', 'scores_line', 'scores_raw']   # what PLNet::infer reads
S1_FROM_S0 = ['juncs_pred', 'lines_pred', 'loi_features', 'loi_features_thin', 'loi_features_aux']
S1_FROM_GLUE = ['idx_lines_for_junctions', 'inverse', 'iskeep_index']
GLUE_INT64 = {name: 'glue/' + name + '_int64' for name in S1_FROM_GLUE}   # what the glue writes


def glue_nodes():
    """The former C++ wireframe matcher, as ONNX nodes. Reads s0 outputs, writes the three s1 inputs (int64)."""
    c = lambda name, value, dtype=np.int64: numpy_helper.from_array(np.array(value, dtype=dtype), 'glue/' + name)
    inits = [c('zero', 0.0, np.float32), c('one_f', 1.0, np.float32), c('flat', [-1]), c('axis0', 0),
             c('axes1', [1]), c('i0', [0])]
    g = lambda s: 'glue/' + s
    n = lambda op, ins, outs, **kw: helper.make_node(op, ins, outs, name=g(outs[0].split('/')[-1]), **kw)
    nodes = [
        # kept line candidates
        n('Greater', ['iskeep', g('zero')], [g('keep_mask')]),
        n('NonZero', [g('keep_mask')], [g('keep_nz')]),
        n('Reshape', [g('keep_nz'), g('flat')], [g('keep')]),
        n('Unsqueeze', [g('keep'), g('axes1')], [GLUE_INT64['iskeep_index']]),
        # junction index pairs of the kept candidates (values are integers stored as float; the C++ code truncated)
        n('Gather', ['idx_junc_to_end_min', g('keep')], [g('jmin_f')], axis=0),
        n('Gather', ['idx_junc_to_end_max', g('keep')], [g('jmax_f')], axis=0),
        n('Cast', [g('jmin_f')], [g('jmin')], to=TensorProto.INT64),
        n('Cast', [g('jmax_f')], [g('jmax')], to=TensorProto.INT64),
        # number of junctions J and the key of each pair
        n('Shape', ['juncs_pred'], [g('jshape')]),
        n('Gather', [g('jshape'), g('i0')], [g('J')], axis=0),
        n('Mul', [g('jmin'), g('J')], [g('jmin_J')]),
        n('Add', [g('jmin_J'), g('jmax')], [g('key')]),
        # occupancy of the J*J pairs
        n('Mul', [g('J'), g('J')], [g('JJ')]),
        helper.make_node('ConstantOfShape', [g('JJ')], [g('occ0')], name=g('occ0'),
                         value=numpy_helper.from_array(np.zeros(1, np.float32))),
        n('Shape', [g('key')], [g('kshape')]),
        helper.make_node('ConstantOfShape', [g('kshape')], [g('ones')], name=g('ones'),
                         value=numpy_helper.from_array(np.ones(1, np.float32))),
        n('ScatterElements', [g('occ0'), g('key'), g('ones')], [g('occ')], axis=0),
        # unique pairs in ascending key order, columns as written by the former C++ code: (key % J, key / J)
        n('Greater', [g('occ'), g('zero')], [g('occ_mask')]),
        n('NonZero', [g('occ_mask')], [g('ukey_nz')]),
        n('Reshape', [g('ukey_nz'), g('flat')], [g('ukey')]),
        n('Mod', [g('ukey'), g('J')], [g('ucol0')]),
        n('Div', [g('ukey'), g('J')], [g('ucol1')]),
        n('Unsqueeze', [g('ucol0'), g('axes1')], [g('ucol0_c')]),
        n('Unsqueeze', [g('ucol1'), g('axes1')], [g('ucol1_c')]),
        n('Concat', [g('ucol0_c'), g('ucol1_c')], [GLUE_INT64['idx_lines_for_junctions']], axis=1),
        # inverse: rank of each candidate's pair among the unique pairs (exact in FP32, J*J < 2^24: the engine
        # builder keeps the glue layers in FP32)
        n('CumSum', [g('occ'), g('axis0')], [g('occ_cs')]),
        n('Sub', [g('occ_cs'), g('one_f')], [g('rank')]),
        n('Gather', [g('rank'), g('key')], [g('inv')], axis=0),
        n('Unsqueeze', [g('inv'), g('axes1')], [g('inv_col')]),
        n('Cast', [g('inv_col')], [GLUE_INT64['inverse']], to=TensorProto.INT64),
    ]
    return nodes, inits


def stage1_nodes(s1):
    """Stage-1 nodes and initializers; internal names get the prefix s1/, its inputs and outputs keep their names.
    Its casts of the glue inputs to int64 become Identity on the glue's int64 tensors."""
    keep = {i.name for i in s1.graph.input} | {o.name for o in s1.graph.output}
    ren = lambda t: t if (t == '' or t in keep) else 's1/' + t
    nodes, inits, replaced = [], [], set()
    for node in s1.graph.node:
        if node.op_type == 'Cast' and node.input[0] in GLUE_INT64:
            assert [a.i for a in node.attribute if a.name == 'to'] == [TensorProto.INT64], node
            replaced.add(node.input[0])
            node = helper.make_node('Identity', [GLUE_INT64[node.input[0]]], list(node.output), name=node.name)
        else:
            assert not set(node.input) & set(GLUE_INT64), f'{node.name} reads a glue input as float'
            node.input[:] = [ren(t) for t in node.input]
        node.name = 's1/' + node.name
        node.output[:] = [ren(t) for t in node.output]
        nodes.append(node)
    assert replaced == set(GLUE_INT64), replaced
    first_candidate_by_min(nodes)
    for init in s1.graph.initializer:
        init.name = ren(init.name)
        inits.append(init)
    return nodes, inits


def first_candidate_by_min(nodes):
    """Stage 1: ScatterElements(zeros, flipped inverse, flipped arange) keeps the first candidate of each unique pair
    only with sequential writes. Make it ScatterElements(int64 max, ..., reduction='min')."""
    scatters = [n for n in nodes if n.op_type == 'ScatterElements']
    assert len(scatters) == 1, scatters
    scatter = scatters[0]
    assert not [a for a in scatter.attribute if a.name == 'reduction'], scatter
    zeros = next(n for n in nodes if scatter.input[0] in n.output)
    assert zeros.op_type == 'ConstantOfShape', zeros
    value = numpy_helper.to_array(zeros.attribute[0].t)
    assert value.dtype == np.int64 and value.tolist() == [0], value
    big = helper.make_node('ConstantOfShape', list(zeros.input), ['s1/first_candidate_init'], name='s1/first_candidate_init',
                           value=numpy_helper.from_array(np.array([np.iinfo(np.int64).max], np.int64)))
    nodes.insert(nodes.index(scatter), big)
    scatter.input[0] = 's1/first_candidate_init'
    scatter.attribute.append(helper.make_attribute('reduction', 'min'))


def raw_scores_node(graph):
    """Identity scores_raw of the heat map before the non-maximum suppression: scores = Where(keep, heat, 0)."""
    where = [n for n in graph.node if 'scores' in n.output]
    assert len(where) == 1 and where[0].op_type == 'Where', 'unexpected producer of scores'
    return helper.make_node('Identity', [where[0].input[1]], ['scores_raw'], name='s0/scores_raw')


def merge(s0_path, s1_path, out_path):
    s0, s1 = onnx.load(s0_path), onnx.load(s1_path)
    assert [o.version for o in s0.opset_import] == [o.version for o in s1.opset_import]
    s1_inputs = {i.name for i in s1.graph.input}
    assert s1_inputs == set(S1_FROM_S0 + S1_FROM_GLUE), s1_inputs

    # stage 0: node names prefixed, tensor names kept (they are the interface)
    nodes = []
    for node in s0.graph.node:
        node.name = 's0/' + node.name
        nodes.append(node)
    inits = list(s0.graph.initializer)

    gn, gi = glue_nodes()
    nodes += gn
    inits += gi

    s1_nodes, s1_inits = stage1_nodes(s1)
    nodes += s1_nodes
    inits += s1_inits

    outs = {o.name: o for o in list(s0.graph.output) + list(s1.graph.output)}
    nodes.append(raw_scores_node(s0.graph))
    outs['scores_raw'] = onnx.ValueInfoProto()
    outs['scores_raw'].CopyFrom(outs['scores'])
    outs['scores_raw'].name = 'scores_raw'
    graph = helper.make_graph(nodes, 'plnet', list(s0.graph.input), [outs[o] for o in OUTPUTS], inits)
    model = helper.make_model(graph, opset_imports=list(s0.opset_import), producer_name='merge_plnet_onnx.py')
    model.ir_version = s0.ir_version
    # ScatterElements reduction='min' needs opset 18 (the converter moves the ReduceMin axes to an input)
    model = version_converter.convert_version(model, 18)
    onnx.checker.check_model(model)
    onnx.save(model, out_path)
    print(f'{out_path}: {len(nodes)} nodes ({len(s0.graph.node)} s0 + {len(gn)} glue + {len(s1_nodes)} s1)')


if __name__ == '__main__':
    here = Path(__file__).resolve().parent.parent / 'output'
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--s0', default=str(here / 'plnet_s0.onnx'))
    ap.add_argument('--s1', default=str(here / 'plnet_s1.onnx'))
    ap.add_argument('--out', default=str(here / 'plnet.onnx'))
    a = ap.parse_args()
    merge(a.s0, a.s1, a.out)
