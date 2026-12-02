cmake_minimum_required(VERSION 3.22)

project("MatrixMultiplication" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# архитектура вашей видеокарты (см. ниже)
set(CMAKE_CUDA_ARCHITECTURES 61)

add_executable(matrix_multiply
    src/Source1.cu
)