cmake_minimum_required(VERSION 3.18)
project(mom6torch_model CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Locate libtorch.  Pass -DTorch_DIR pointing to the Torch cmake directory.
# Example (CPU-only torch):
#   cmake -DTorch_DIR=/path/to/torch/share/cmake/Torch ..
# Example (from a venv):
#   cmake -DTorch_DIR=$(python3 -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent / 'share/cmake/Torch')") ..
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_library(mom6torch_model STATIC model.cpp linear_model.cpp)
target_include_directories(mom6torch_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mom6torch_model PUBLIC "${TORCH_LIBRARIES}")

add_executable(mom6torch_smoke main.cpp)
target_link_libraries(mom6torch_smoke PRIVATE mom6torch_model)
