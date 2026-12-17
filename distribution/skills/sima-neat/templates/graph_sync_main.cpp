#include <neat.h>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iostream>

int main() {
  namespace neat = simaai::neat;

  try {
    neat::InputOptions options;
    options.payload_type = neat::PayloadType::Tensor;
    options.format = neat::FormatTag::FP32;
    options.width = 8;
    options.height = 8;
    options.depth = 3;

    neat::TensorList inputs(1);
    auto& input = inputs.front();
    input.shape = {options.height, options.width, options.depth};
    input.layout = neat::TensorLayout::HWC;
    input.dtype = neat::TensorDType::Float32;
    const auto elements = static_cast<std::size_t>(options.height) * options.width * options.depth;
    input.storage = neat::make_cpu_owned_storage(elements * sizeof(float));
    {
      auto mapping = input.storage->map(neat::MapMode::Write);
      std::fill_n(static_cast<float*>(mapping.data), elements, 1.0F);
    }

    neat::Graph graph;
    graph.add(neat::nodes::Input(options));
    graph.add(neat::nodes::Output());

    auto run = graph.build(inputs);
    if (run.run(inputs, /*timeout_ms=*/5000).empty()) {
      std::cerr << "Run::run: expected a tensor output\n";
      return 1;
    }

    std::cout << "Received a tensor output\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
