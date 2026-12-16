import pytest

import pyneat as pn


@pytest.mark.torch_interop
def test_tensor_torch_roundtrip_cpu():
  torch = pytest.importorskip("torch")

  src = torch.arange(0, 12, dtype=torch.float32).reshape(3, 4)
  tensor = pn.Tensor.from_torch(src, copy=False, memory=pn.TensorMemory.CPU)
  out = tensor.to_torch(copy=False)

  assert out.shape == src.shape
  assert out.dtype == src.dtype
  assert torch.equal(out, src)


@pytest.mark.torch_interop
@pytest.mark.parametrize("shape,layout", [
    ((1, 77, 512), pn.TensorLayout.Unknown),
    ((3, 8, 8), pn.TensorLayout.CHW),
])
def test_tensor_from_torch_infers_layout(shape, layout):
  torch = pytest.importorskip("torch")

  tensor = pn.Tensor.from_torch(torch.zeros(shape), copy=True, memory=pn.TensorMemory.CPU)

  assert tensor.layout == layout


@pytest.mark.torch_interop
def test_tensor_from_torch_preserves_gray8_pixels():
  torch = pytest.importorskip("torch")
  pixels = torch.arange(48, dtype=torch.uint8).reshape(1, 6, 8)
  tensor = pn.Tensor.from_torch(pixels, image_format=pn.PixelFormat.GRAY8,
                                memory=pn.TensorMemory.CPU)
  assert tensor.layout == pn.TensorLayout.HWC
  assert torch.equal(tensor.to_torch(), pixels.reshape(6, 8, 1))
