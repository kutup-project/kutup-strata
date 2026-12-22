# DeepSeek-V4.1-Flash-1214 (strata-ds41) HIP/CUDA engine & kernels
if(NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)
  return()
endif()

set(_ds41_gpu_srcs
  kernels/attn_index.cu
  kernels/attn_mqa.cu
  kernels/attn_out.cu
  kernels/attn_out_grouped.cu
  kernels/dspark_kernels.cu
  kernels/dspark_markov.cu
  kernels/dspark_moe.cu
  kernels/engram.cu
  kernels/mhc.cu
  kernels/ops.cu
  kernels/q_path.cu
  kernels/router.cu
  kernels/row_norm.cu
)

if(STRATA_ENABLE_HIP)
  set_source_files_properties(${_ds41_gpu_srcs} PROPERTIES LANGUAGE HIP)
else()
  set_source_files_properties(${_ds41_gpu_srcs} PROPERTIES LANGUAGE CUDA)
endif()

add_library(strata_ds41_kernels STATIC
  ds41_dspark.cpp
  ds41_engine.cpp
  model_file.cpp
  pack.cpp
  kernels/engram_hash.cpp
  ${_ds41_gpu_srcs}
)

target_include_directories(strata_ds41_kernels PUBLIC
  "${CMAKE_SOURCE_DIR}/include"
)
target_compile_features(strata_ds41_kernels PUBLIC cxx_std_17)

find_package(Threads REQUIRED)
if(STRATA_ENABLE_HIP)
  target_include_directories(strata_ds41_kernels PUBLIC
    "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  target_link_libraries(strata_ds41_kernels PUBLIC strata_kernels strata_kernels_cpu strata_hip_runtime Threads::Threads)
else()
  target_link_libraries(strata_ds41_kernels PUBLIC strata_kernels strata_kernels_cpu CUDA::cudart Threads::Threads)
endif()

add_executable(strata-ds41 ds41_main.cpp)
target_link_libraries(strata-ds41 PRIVATE strata_ds41_kernels)

add_executable(ds41_kernels_test ds41_kernels_test.cpp)
target_link_libraries(ds41_kernels_test PRIVATE strata_ds41_kernels)
if(STRATA_BUILD_TESTS)
  add_test(NAME ds41_kernels_test COMMAND ds41_kernels_test)
endif()
