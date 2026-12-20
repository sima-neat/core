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
    if (!run.push(inputs)) {
      std::cerr << "Run::push: input was not accepted. " << run.last_error() << '\n';
      return 1;
    }

    neat::Sample output;
    neat::PullError error;
    switch (run.pull(/*timeout_ms=*/5000, output, &error)) {
    case neat::PullStatus::Ok:
      std::cout << "Received an output sample\n";
      return 0;
    case neat::PullStatus::Timeout:
      std::cerr << "Run::pull: no output within 5000 ms\n";
      break;
    case neat::PullStatus::Closed:
      std::cerr << "Run::pull: output closed before a sample arrived\n";
      break;
    case neat::PullStatus::Error:
      std::cerr << "Run::pull: " << error.message << '\n';
      break;
    }
    return 1;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
