---
title: DSP kernels and graphs catalog
description: DSP preprocessing and tensor transforms before and after MLA inference.
sidebar_position: 3
slug: /develop-apps/advanced-concepts/cvu_kernels
---

# DSP kernels and graphs catalog

Neat uses DSP (EV74) kernels for image preprocessing and tensor transforms around MLA inference. The model contract determines which stages the planner builds.

## Kernel families

### Preprocess kernels

The fused `Preproc` node runs on the DSP before MLA inference. Image preprocessing can include these operations.

- **Resize** — bilinear / nearest scaling, with optional letterbox or center-crop.
- **Color convert** — RGB ↔ BGR, NV12 → RGB, I420 → RGB, GRAY8 ↔ packed.
- **Layout convert** — HWC ↔ CHW, axis permutation.
- **Normalize** — per-channel mean/stddev (FP32 in, FP32 out).

### Boundary kernels

Bridge FP32 / BF16 / INT8 across the MLA boundary:

- **Quant** — FP32 → INT8 with scale + zero-point.
- **Dequant** — INT8 → FP32 with scale + zero-point.
- **Cast** — FP32 ↔ BF16 (no scale / zero-point).
- **Tess** / **Detess** — layout shuffle into / out of MLA tile geometry. Same bytes, different order.

### Model-bound dequantization {#model-bound-dequantization}

`DequantOptions(model)` uses the compiled parameters when the model route includes an unfused `Dequant` stage. The FP32 result is `(input - q_zp) / q_scale`. The multiplier must be finite and positive in FP32, and its reciprocal must also be finite in FP32. The zero point must be in `[-128, 127]`.

In C++, use `q_scale` or `q_zp` to set one value for every output, or `q_scale_by_output` and `q_zp_by_output` to set values by name. Conflicting edits to the scalar and a named value for the same parameter are rejected. In Python, assign a number or a dictionary to `q_scale` or `q_zp`; when a field returns a mapping, you can edit it in place. Assigning a number or a dictionary checks each value, and one that does not convert raises `NeatError` with `misconfig.option_out_of_range`; an entry set in place or with `update` that does not convert raises Python's own `TypeError`.

Use the published `tensor.route.name` as the key, not its position or the graph endpoint name. With no scalar override, names you omit keep their compiled values. Scale and zero point are independent: erase a named entry or clear a C++ scalar with `std::nullopt`, or assign `None` to the Python field to restore the model values for that parameter; the field then reads `None`. The override affects only the `Dequant` node you create; it does not change the model.

Place the node after the model's inference: directly after `model.inference()`, after pass-through nodes such as a queue, or with options from another `Model` loaded from the same archive. A graph that feeds INT8 tensors from its input to a model-bound node is refused when it is built; for those tensors, use `DequantOptions()` with `q_scale` and `q_zp`.

### Fused kernels

Combinations the planner picks when a model's contract demands the boundary kernels but doesn't include them in the MLA stage:

- **QuantTess** — fuse Quant + Tess.
- **DetessDequant** — fuse Detess + Dequant.
- **CastTess** / **DetessCast** — fuse Cast with Tess on the BF16 path.

### Generic Preproc

Use the model's `preprocess` options to configure the supported transforms in the fused DSP stage. See the [Preproc node](/reference/nodes/preproc) for the available options.

## How graphs compose

The four [`PreprocessGraphFamily`](/reference/cppapi/files/include-model-preprocessplan-h) values map to four kernel chains:

| Graph family | Chain (input → MLA) |
|--------------|---------------------|
| `Preproc` | Resize → ColorConvert → Normalize → MLA (which tessellates internally) |
| `Quant` | Resize → ColorConvert → Normalize → Quant → MLA (which tessellates internally) |
| `Tess` | Resize → ColorConvert → Normalize → Tess → MLA |
| `QuantTess` | Resize → ColorConvert → Normalize → QuantTess → MLA |

The dual on the output side — `Postproc` / `Detess` / `DetessDequant` / pass-through — depends on whether the MLA's compiled output kernel includes detess/dequant.

See [the dtype contract](/develop-apps/advanced-concepts/dtype_contract) for why these four families exist.

### BoxDecode

BoxDecode runs on the CPU after MLA inference and returns a decoded tensor. See [BoxDecode decode types](/reference/boxdecode_decode_types) for the output layouts.
