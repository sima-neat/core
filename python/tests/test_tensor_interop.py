import ctypes
import gc
import warnings
import pytest
import numpy as np

import pyneat as pn


def test_output_placement_options():
  options = pn.OutputOptions.latest()
  assert options.placement == pn.OutputPlacement.Auto
  options.placement = pn.OutputPlacement.DSP
  route = pn.ModelRouteOptions()
  assert route.output.placement == pn.OutputPlacement.Auto
  route.output = options
  assert route.output.placement == pn.OutputPlacement.DSP
  assert route.output.max_buffers == 1 and route.output.drop
  route.output.max_buffers = 7
  route.output.placement = pn.OutputPlacement.Auto
  assert route.output.max_buffers == 7
  assert route.output.placement == pn.OutputPlacement.Auto
  assert options.max_buffers == 1
  assert options.placement == pn.OutputPlacement.DSP


def test_tensor_from_numpy_cpu_zero_copy_roundtrip():
  arr = np.arange(12, dtype=np.float32).reshape(3, 4)
  tensor = pn.Tensor.from_numpy(arr, copy=False, memory=pn.TensorMemory.CPU)

  out = tensor.to_numpy(copy=False)
  assert out.shape == (3, 4)
  assert out.dtype == np.float32
  np.testing.assert_array_equal(out, arr)

  arr[0, 0] = 123.0
  out2 = tensor.to_numpy(copy=False)
  assert float(out2[0, 0]) == 123.0


@pytest.mark.parametrize("copy", [False, True])
def test_bfloat16_numpy_expansion(copy):
  words = np.array([0x3f80, 0xc020, 0x8000, 0x7f80, 0x7fc1, 0x0001], dtype=np.uint16)
  source = np.zeros((3, 4), dtype=np.uint16)
  view = source[:, ::2]
  view[:] = words.reshape(3, 2)
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  tensor.dtype = pn.TensorDType.BFloat16
  result = tensor.to_numpy(copy=copy)
  assert result.dtype == np.float32
  assert result.shape == view.shape
  source.fill(0)
  np.testing.assert_array_equal(result.view(np.uint32), (words.astype(np.uint32) << 16).reshape(3, 2))


def test_tensor_from_numpy_copy_isolation():
  arr = np.arange(6, dtype=np.int32).reshape(2, 3)
  tensor = pn.Tensor.from_numpy(arr, copy=True)

  assert tensor.device.type == pn.DeviceType.DSP

  arr[0, 0] = -999
  out = tensor.to_numpy(copy=False)
  assert int(out[0, 0]) != -999


def test_tensor_from_dlpack_generic():
  arr = np.arange(8, dtype=np.uint8).reshape(2, 4)
  tensor = pn.Tensor.from_dlpack(arr, copy=False, memory=pn.TensorMemory.CPU)
  out = tensor.to_numpy(copy=False)
  np.testing.assert_array_equal(out, arr)


@pytest.mark.parametrize("factory", [pn.Tensor.from_numpy, pn.Tensor.from_dlpack])
@pytest.mark.parametrize("shape,layout", [
    ((1, 77, 512), pn.TensorLayout.Unknown),
    ((1, 3584, 64), pn.TensorLayout.Unknown),
    ((1, 16, 256), pn.TensorLayout.Unknown),
    ((1, 77, 3), pn.TensorLayout.Unknown),
    ((1, 77, 8), pn.TensorLayout.Unknown),
    ((1, 77, 4), pn.TensorLayout.Unknown),
    ((1, 3, 4), pn.TensorLayout.Unknown),
    ((1, 1, 1), pn.TensorLayout.Unknown),
    ((4, 8, 8), pn.TensorLayout.CHW),
    ((8, 8, 1), pn.TensorLayout.HWC),
    ((2, 8, 8), pn.TensorLayout.Unknown),
    ((3, 8, 8), pn.TensorLayout.CHW),
    ((8, 8, 3), pn.TensorLayout.HWC),
    ((1, 7), pn.TensorLayout.HW),
])
def test_tensor_import_infers_layout(factory, shape, layout):
  arr = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
  tensor = factory(arr, copy=True, memory=pn.TensorMemory.CPU)
  assert tensor.layout == layout
  assert tuple(tensor.shape) == shape
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), arr)


@pytest.mark.parametrize("factory", [pn.Tensor.from_numpy, pn.Tensor.from_dlpack])
def test_tensor_import_preserves_explicit_single_channel_chw(factory):
  arr = np.arange(48, dtype=np.float32).reshape(1, 6, 8)
  tensor = factory(arr, copy=True, layout=pn.TensorLayout.CHW, memory=pn.TensorMemory.CPU)
  assert tensor.layout == pn.TensorLayout.CHW
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), arr)


def test_tensor_import_explicit_unknown_image_format_infers_chw():
  arr = np.arange(48, dtype=np.uint8).reshape(1, 6, 8)
  tensor = pn.Tensor.from_numpy(arr, image_format=pn.PixelFormat.UNKNOWN, copy=True,
                                memory=pn.TensorMemory.CPU)
  assert tensor.layout == pn.TensorLayout.CHW


@pytest.mark.parametrize("factory", [pn.Tensor.from_numpy, pn.Tensor.from_dlpack])
@pytest.mark.parametrize("copy", [False, True])
def test_tensor_import_converts_single_channel_gray8_to_hwc(factory, copy):
  arr = np.arange(64, dtype=np.uint8).reshape(1, 8, 8)
  with warnings.catch_warnings():
    warnings.filterwarnings("error", message=".*full memory copy.*")
    tensor = factory(arr, copy=copy, image_format=pn.PixelFormat.GRAY8, memory=pn.TensorMemory.CPU)
  assert np.shares_memory(tensor.to_numpy(copy=False), arr) == (not copy)
  assert tensor.layout == pn.TensorLayout.HWC
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), arr.reshape(8, 8, 1))


@pytest.mark.parametrize("factory", [pn.Tensor.from_numpy, pn.Tensor.from_dlpack])
@pytest.mark.parametrize("pixel_stride", [1, 2])
def test_tensor_import_gray8_packs_strided_rows(factory, pixel_stride):
  source = np.arange(12 * 16, dtype=np.uint8).reshape(12, 16)
  chw = source[::2, :8 * pixel_stride:pixel_stride][None]
  tensor = factory(chw, copy=False, image_format=pn.PixelFormat.GRAY8,
                   memory=pn.TensorMemory.CPU)
  view = tensor.to_numpy(copy=False)
  assert tensor.layout == pn.TensorLayout.HWC
  assert not np.shares_memory(view, chw)
  assert view.flags.c_contiguous
  np.testing.assert_array_equal(view, chw.reshape(6, 8, 1))


@pytest.mark.parametrize("strides", [(1, 1), (0, 8), (16, 0)])
@pytest.mark.parametrize("copy", [False, True])
def test_tensor_import_gray8_packs_overlapping_pixels(strides, copy):
  source = np.arange(6 * 16, dtype=np.uint8)
  chw = np.ndarray((1, 6, 8), dtype=np.uint8, buffer=source, strides=(0, *strides))
  tensor = pn.Tensor.from_numpy(chw, copy=copy, image_format=pn.PixelFormat.GRAY8,
                                memory=pn.TensorMemory.CPU)
  pixels = tensor.to_numpy(copy=False)
  assert tensor.layout == pn.TensorLayout.HWC
  assert pixels.flags.c_contiguous
  np.testing.assert_array_equal(pixels, chw[0, :, :, None])


def test_tensor_from_list_leaves_leading_one_untagged():
  tensor = pn.Tensor.from_list(list(range(48)), shape=(1, 6, 8), memory=pn.TensorMemory.CPU)
  assert tensor.layout == pn.TensorLayout.Unknown
  np.testing.assert_array_equal(tensor.to_numpy(), np.arange(48).reshape(1, 6, 8))


@pytest.mark.parametrize("dtype", [np.int32, np.float32, np.float64])
@pytest.mark.parametrize("copy", [False, True])
def test_rank_zero_dlpack_copy_and_lifetime(dtype, copy):
  source = np.array(37, dtype=dtype)
  tensor = pn.Tensor.from_dlpack(source, copy=copy, memory=pn.TensorMemory.CPU)
  cloned = tensor.clone()
  expected = source.tobytes()
  assert bytes(tensor.copy_dense_bytes_tight()) == expected
  assert bytes(tensor.copy_payload_bytes()) == expected
  assert bytes(cloned.copy_dense_bytes_tight()) == expected
  source[...] = 91
  assert tensor.to_numpy(copy=False).shape == ()
  assert tensor.to_numpy(copy=False).item() == (37 if copy else 91)
  exported = cloned.to_numpy(copy=False)
  del tensor, cloned, source
  gc.collect()
  assert exported.shape == ()
  assert exported.dtype == dtype
  assert exported.item() == 37


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory["A65"],
                                   pn.TensorMemory.DSP, pn.TensorMemory.MLA])
def test_tensor_copy_placement_isolates_strided_source(memory):
  source = np.arange(120, dtype=np.float32).reshape(10, 12)
  view = source[1:9:2, 2:12:2]
  expected = view.copy()
  tensor = pn.Tensor.from_numpy(view, copy=True, memory=memory)
  source.fill(-99)
  del view, source
  gc.collect()
  np.testing.assert_array_equal(tensor.to_numpy(copy=False), expected)
  assert not tensor.read_only


def test_dsp_transfer_and_deprecated_cvu_reuse_storage():
  source = np.arange(8, dtype=np.uint8).reshape(2, 4)
  cpu = pn.Tensor.from_numpy(source, copy=True, memory="cpu")
  dsp = cpu.dsp()
  assert dsp.device.type == pn.DeviceType.DSP
  np.testing.assert_array_equal(dsp.to_numpy(copy=True), source)
  with pytest.warns(DeprecationWarning, match=r"Use Tensor\.dsp\(\)"):
    legacy = dsp.cvu()
  assert legacy.storage is dsp.storage
  assert dsp.dsp().storage is dsp.storage


@pytest.mark.parametrize("old,new,device", [
    ("a65", "cpu", pn.DeviceType.CPU),
    ("ev74", "dsp", pn.DeviceType.DSP),
    ("cvu", "dsp", pn.DeviceType.DSP),
])
def test_deprecated_tensor_memory_strings(old, new, device):
  data = np.arange(4, dtype=np.int32)
  with pytest.warns(DeprecationWarning, match=f"Use '{new}'"):
    legacy = pn.Tensor.from_numpy(data, copy=True, memory=old)
  canonical = pn.Tensor.from_numpy(data, copy=True, memory=new)
  assert canonical.device.type == legacy.device.type == device
  np.testing.assert_array_equal(legacy.to_numpy(copy=True), canonical.to_numpy(copy=True))


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
def test_tensor_from_numpy_accepts_zero_stride_on_added_axis(memory):
  source = np.arange(96, dtype=np.float32).reshape(4, 4, 6)
  view = source[:, :, ::2][None]
  assert view.strides[0] == 0
  expected = view.copy()
  tensor = pn.Tensor.from_numpy(view, copy=True, memory=memory)
  assert list(tensor.shape) == [1, 4, 4, 3]
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), expected)


def _read_only_frame():
  frame = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
  frame.flags.writeable = False
  return frame


def _read_only_bytes():
  return np.frombuffer(bytes(range(64)), dtype=np.uint8)


_REVERSED_VIEWS = {
    "channels": lambda image: image[..., ::-1],
    "columns": lambda image: image[:, ::-1],
    "rows": lambda image: image[::-1],
}


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
@pytest.mark.parametrize("make_source", [_read_only_frame, _read_only_bytes])
def test_tensor_from_numpy_copies_read_only_array(make_source, memory):
  source = make_source()
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  assert not tensor.read_only
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), source)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("view", sorted(_REVERSED_VIEWS))
def test_tensor_from_numpy_copies_reversed_view(view, dtype, memory):
  source = np.arange(4 * 6 * 3, dtype=dtype).reshape(4, 6, 3)
  reversed_view = _REVERSED_VIEWS[view](source)
  expected = reversed_view.copy()
  tensor = pn.Tensor.from_numpy(reversed_view, copy=True, memory=memory,
                                image_format=pn.PixelFormat.RGB)
  source.fill(0)
  assert list(tensor.shape) == [4, 6, 3]
  assert not tensor.read_only
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), expected)


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP])
def test_import_without_copy_refuses_read_only_and_reversed_arrays(memory):
  image = np.zeros((4, 6, 3), dtype=np.uint8)
  cases = [(_read_only_frame(), "read-only"), (_read_only_bytes(), "read-only"),
           *((view(image), "negative stride") for view in _REVERSED_VIEWS.values())]
  for source, cause in cases:
    for call in (lambda: pn.Tensor.from_numpy(source, copy=False, memory=memory),
                 lambda: pn.Tensor.from_dlpack(source, copy=False, memory=memory),
                 lambda: pn.Run().push([source], copy=False)):
      with pytest.raises(pn.NeatError, match=cause) as error:
        call()
      assert "copy=True" in str(error.value)
      assert error.value.error_code == pn.ERROR_INPUT_SHAPE


@pytest.mark.parametrize("shape, axis", [((4, 6, 1), 2), ((1, 6, 3), 0)])
def test_import_without_copy_accepts_reversed_size_one_axis(shape, axis):
  view = np.flip(np.zeros(shape, dtype=np.uint8), axis)
  assert view.strides[axis] < 0
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  view.fill(7)
  np.testing.assert_array_equal(tensor.to_numpy(copy=True), view)


def test_run_push_copies_read_only_and_reversed_arrays():
  image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
  graph = pn.Graph()
  graph.add(pn.nodes.input("in"))
  graph.add(pn.nodes.output())
  run = graph.build([pn.Tensor.from_numpy(image, copy=True, image_format=pn.PixelFormat.RGB)])
  try:
    for source in (_read_only_frame(), *(view(image) for view in _REVERSED_VIEWS.values())):
      assert run.push([source], copy=True, image_format=pn.PixelFormat.RGB)
      result, = run.pull_tensors(5000)
      np.testing.assert_array_equal(result.to_numpy(copy=True), source)
  finally:
    run.close()


class _DLDevice(ctypes.Structure):
  _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
  _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
  _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int32),
              ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
              ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
  _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p),
              ("deleter", ctypes.c_void_p)]


class _StridedUint8Producer:
  """Exports a uint8 view of `buffer` with the given shape and element strides over DLPack."""

  def __init__(self, buffer, shape, strides):
    self._buffer = buffer
    self._shape = (ctypes.c_int64 * len(shape))(*shape)
    self._strides = (ctypes.c_int64 * len(strides))(*strides)
    self._managed = _DLManagedTensor()
    tensor = self._managed.dl_tensor
    tensor.data = buffer.ctypes.data
    tensor.device = _DLDevice(1, 0)  # kDLCPU
    tensor.ndim = len(shape)
    tensor.dtype = _DLDataType(1, 8, 1)  # kDLUInt, 8 bits
    tensor.shape = self._shape
    tensor.strides = self._strides

  def __dlpack__(self, **_):
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new_capsule(ctypes.addressof(self._managed), b"dltensor", None)

  def __dlpack_device__(self):
    return (1, 0)


def test_tensor_from_dlpack_accepts_huge_overlapping_view():
  size = 3_000_000
  buffer = np.zeros(3 * size, dtype=np.uint8)
  producer = _StridedUint8Producer(buffer, (size, size, size), (1, 1, 1))
  tensor = pn.Tensor.from_dlpack(producer, copy=False, memory=pn.TensorMemory.CPU)
  assert list(tensor.shape) == [size, size, size]


@pytest.mark.parametrize("memory", [pn.TensorMemory.CPU, pn.TensorMemory.DSP,
                                   pn.TensorMemory.MLA])
def test_numpy_export_outlives_tensor_and_source(memory):
  source = np.arange(64, dtype=np.float32).reshape(8, 8)
  expected = source.copy()
  tensor = pn.Tensor.from_numpy(source, copy=True, memory=memory)
  exported = tensor.to_numpy(copy=False)
  del tensor, source
  gc.collect()
  np.testing.assert_array_equal(exported, expected)


def test_concurrent_device_import_and_export_keep_owners():
  from concurrent.futures import ThreadPoolExecutor

  def roundtrip(seed):
    for offset in range(16):
      source = np.arange(2048, dtype=np.float32) + seed + offset
      expected = source.copy()
      tensor = pn.Tensor.from_numpy(source, copy=True, memory=pn.TensorMemory.DSP)
      source.fill(-1)
      exported = tensor.to_numpy(copy=False)
      del tensor, source
      np.testing.assert_array_equal(exported, expected)

  with ThreadPoolExecutor(max_workers=4) as executor:
    list(executor.map(roundtrip, range(4)))


def test_explicit_tiled_storage_rejects_dense_exports():
  stored = np.arange(32, dtype=np.uint8).reshape(1, 1, 2, 16)
  tensor = pn.Tensor.from_numpy(stored, copy=False, memory=pn.TensorMemory.CPU)
  tess = pn.TessSpec()
  tess.format = "MLA_TILED_UINT8_PAD16"
  tess.slice_shape = [1, 1, 1, 16]
  tess.axes = [0, 1, 2, 3]
  tess.storage_bytes = stored.nbytes
  semantic = tensor.semantic
  semantic.tess = tess
  tensor.semantic = semantic

  assert tensor.has_tiled_storage()
  assert not tensor.is_contiguous()
  for export in (tensor.__dlpack__, tensor.contiguous,
                 tensor.copy_dense_bytes_tight, lambda: tensor.to_numpy(copy=False)):
    with pytest.raises(RuntimeError, match="tiled storage"):
      export()
  clone = tensor.clone()
  assert clone.has_tiled_storage()
  assert clone.semantic.tess.axes == tess.axes
  assert bytes(clone.copy_payload_bytes()) == stored.tobytes()

  # Historical dtype-format annotations alone are not physical tile metadata.
  tess.storage_bytes = 0
  semantic.tess = tess
  tensor.semantic = semantic
  assert not tensor.has_tiled_storage()
  np.testing.assert_array_equal(tensor.to_numpy(copy=False), stored)


# --- Dense geometry that does not fit the storage -------------------------------------------
#
# The tensor wraps the first 16 bytes of a larger NumPy buffer, so a read past the 16-byte
# storage stays inside memory that is valid for the test.


def _cpu_tensor_over_prefix():
  backing = np.arange(1024, dtype=np.uint8) % 251
  tensor = pn.Tensor.from_numpy(backing[:16].reshape(4, 4), copy=False, memory=pn.TensorMemory.CPU)
  assert tensor.storage.size_bytes == 16
  return backing, tensor


def _grow_shape_keep_strides(t):
  t.shape = [8, 8]


def _wide_row_stride(t):
  t.strides_bytes = [100, 1]


def _offset_far_past_end(t):
  t.byte_offset = 1000


def _stride_rank_mismatch(t):
  t.shape = [2, 2, 4]


def _negative_dimension(t):
  t.shape = [4, -4]


_BAD_GEOMETRY = [
    _grow_shape_keep_strides, _wide_row_stride, _offset_far_past_end, _stride_rank_mismatch,
    _negative_dimension
]
_BAD_GEOMETRY_IDS = [f.__name__.lstrip("_") for f in _BAD_GEOMETRY]


@pytest.mark.parametrize("edit", _BAD_GEOMETRY, ids=_BAD_GEOMETRY_IDS)
def test_validate_rejects_dense_geometry_outside_storage(edit):
  _, tensor = _cpu_tensor_over_prefix()
  ok, message = tensor.validate()
  assert ok, message
  edit(tensor)
  ok, message = tensor.validate()
  assert not ok
  assert message


@pytest.mark.parametrize("edit", _BAD_GEOMETRY, ids=_BAD_GEOMETRY_IDS)
def test_to_numpy_refuses_dense_geometry_outside_storage(edit):
  _, tensor = _cpu_tensor_over_prefix()
  edit(tensor)
  with pytest.raises(RuntimeError):
    tensor.to_numpy(copy=False)
  with pytest.raises(RuntimeError):
    tensor.to_numpy(copy=True)
  with pytest.raises(RuntimeError):
    np.from_dlpack(tensor)


@pytest.mark.parametrize("copy", [False, True])
def test_to_numpy_exports_sub_view_inside_storage(copy):
  backing, tensor = _cpu_tensor_over_prefix()
  tensor.shape = [2, 4]
  tensor.byte_offset = 8
  assert tensor.validate()[0]
  np.testing.assert_array_equal(tensor.to_numpy(copy=copy), backing[8:16].reshape(2, 4))


@pytest.mark.parametrize("copy", [False, True])
def test_to_numpy_exports_strided_view_with_gaps(copy):
  view = np.arange(24, dtype=np.int16).reshape(3, 8)[:, ::2]
  tensor = pn.Tensor.from_numpy(view, copy=False, memory=pn.TensorMemory.CPU)
  assert tensor.validate()[0]
  np.testing.assert_array_equal(tensor.to_numpy(copy=copy), view)


def test_zero_element_tensor_validates_and_exports():
  _, tensor = _cpu_tensor_over_prefix()
  tensor.shape = [0, 6]
  tensor.strides_bytes = []
  ok, message = tensor.validate()
  assert ok, message
  assert tensor.to_numpy(copy=False).shape == (0, 6)


def test_rank_zero_scalar_validates_and_exports():
  backing = np.arange(8, dtype=np.uint8)
  tensor = pn.Tensor.from_numpy(backing.view(np.int32).reshape(2), copy=False,
                                memory=pn.TensorMemory.CPU)
  tensor.shape = []
  tensor.strides_bytes = []
  tensor.byte_offset = 4
  ok, message = tensor.validate()
  assert ok, message
  assert tensor.to_numpy(copy=False).item() == backing.view(np.int32)[1]
