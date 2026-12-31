cmake_minimum_required(VERSION 3.20)
project(gemm_capstone C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenMP REQUIRED COMPONENTS C)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OPENBLAS REQUIRED IMPORTED_TARGET openblas)

# Build variant: O3 (default), O3_novec, O0, O3_autopar (GCC), O3_polly (Clang)
set(GEMM_VARIANT "O3" CACHE STRING "Optimization variant: O3 | O3_novec | O0 | O3_autopar | O3_polly")
set_property(CACHE GEMM_VARIANT PROPERTY STRINGS O3 O3_novec O0 O3_autopar O3_polly)
# GCC auto-parallelization fixes the thread count at compile time
set(GEMM_AUTOPAR_THREADS 8 CACHE STRING "Threads for O3_autopar")

# -falign-loops=64: every loop starts on a 64-byte boundary. Otherwise a kernel's tiny hot loop may
# happen to cross a 64-byte instruction-fetch block, which alone changes its speed by ~5-9 %
# (results/20261025_011500_loop_alignment/).
if(GEMM_VARIANT STREQUAL "O3")
  set(GEMM_OPT_FLAGS -O3 -march=native -falign-loops=64)
elseif(GEMM_VARIANT STREQUAL "O3_novec")
  set(GEMM_OPT_FLAGS -O3 -march=native -fno-tree-vectorize -falign-loops=64)
elseif(GEMM_VARIANT STREQUAL "O0")
  set(GEMM_OPT_FLAGS -O0)
elseif(GEMM_VARIANT STREQUAL "O3_autopar")
  set(GEMM_OPT_FLAGS -O3 -march=native -falign-loops=64 -ftree-parallelize-loops=${GEMM_AUTOPAR_THREADS})
elseif(GEMM_VARIANT STREQUAL "O3_polly")
  # SHELL: keeps each -mllvm next to its option (CMake would merge repeated flags)
  set(GEMM_OPT_FLAGS -O3 -march=native -falign-loops=64 "SHELL:-mllvm -polly" "SHELL:-mllvm -polly-parallel")
else()
  message(FATAL_ERROR "Unknown GEMM_VARIANT '${GEMM_VARIANT}'")
endif()
# Extra flags appended to the variant's, for the compiler flag study. Use the one-token form
# (--param=name=value): CMake drops repeated tokens such as a second "--param".
#   -DGEMM_EXTRA_FLAGS="--param=parloops-min-per-thread=2 -floop-parallelize-all"
set(GEMM_EXTRA_FLAGS "" CACHE STRING "Extra compiler flags, appended to the variant's")
separate_arguments(GEMM_EXTRA_LIST UNIX_COMMAND "${GEMM_EXTRA_FLAGS}")
list(APPEND GEMM_OPT_FLAGS ${GEMM_EXTRA_LIST})
# so the run scripts can record the exact flags in meta.txt
string(JOIN " " GEMM_FLAGS_TEXT ${GEMM_OPT_FLAGS})
string(REPLACE "SHELL:" "" GEMM_FLAGS_TEXT "${GEMM_FLAGS_TEXT}")
file(WRITE ${CMAKE_BINARY_DIR}/flags.txt "${GEMM_FLAGS_TEXT}\n")

# Vectorization reports, written to ${CMAKE_BINARY_DIR}/vecreport/
option(GEMM_VEC_REPORT "Save compiler vectorization reports" OFF)
set(GEMM_REPORT_DIR ${CMAKE_BINARY_DIR}/vecreport)
if(GEMM_VEC_REPORT)
  file(MAKE_DIRECTORY ${GEMM_REPORT_DIR})
endif()

# Apply variant flags + OpenMP (+ optional vec report) to a target
function(gemm_configure target)
  target_compile_options(${target} PRIVATE ${GEMM_OPT_FLAGS} -Wall -Wextra)
  # extra flags also at link time: some need it (e.g. -fprofile-generate)
  target_link_options(${target} PRIVATE ${GEMM_EXTRA_LIST})
  target_link_libraries(${target} PRIVATE OpenMP::OpenMP_C m)
  if(GEMM_VEC_REPORT)
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
      target_compile_options(${target} PRIVATE
        -fopt-info-loop-vec-all=${GEMM_REPORT_DIR}/${target}.txt)
    elseif(CMAKE_C_COMPILER_ID MATCHES "Clang")
      target_compile_options(${target} PRIVATE
        -Rpass=loop-vectorize -Rpass-missed=loop-vectorize
        -Rpass-analysis=loop-vectorize)
    endif()
  endif()
  # Record the toolchain so the harness can write it to every CSV row
  target_compile_definitions(${target} PRIVATE
    GEMM_COMPILER="${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION}"
    GEMM_VARIANT_NAME="${GEMM_VARIANT}")
endfunction()

# ---- Smoke tests (toolchain verification) ----
add_executable(omp_hello tests/smoke/omp_hello.c)
gemm_configure(omp_hello)

add_executable(blas_sgemm tests/smoke/blas_sgemm.c)
gemm_configure(blas_sgemm)
target_link_libraries(blas_sgemm PRIVATE PkgConfig::OPENBLAS)

enable_testing()
add_test(NAME omp_hello COMMAND omp_hello)
add_test(NAME blas_sgemm COMMAND blas_sgemm)

# ---- Benchmark: harness + kernels ----
# GEMM_CONST_N=2048 builds v1, v2 and v5 for that one size (src/const_n/): what can the
# compiler parallelize when it knows the sizes? Only for the auto-parallelization study.
set(GEMM_CONST_N "" CACHE STRING "Fixed matrix size for v1, v2 and v5 (empty = any size)")
if(GEMM_CONST_N)
  set(GEMM_SIZED_DIR src/const_n)
else()
  set(GEMM_SIZED_DIR src/kernels)
endif()
add_executable(gemm
  src/harness/bench.c
  src/kernels/v0_ijk.c
  ${GEMM_SIZED_DIR}/v1_ikj.c
  ${GEMM_SIZED_DIR}/v2_ikj_blocked.c
  src/kernels/v3_ikj_packed.c
  ${GEMM_SIZED_DIR}/v5_micro.c
  src/kernels/v6_micro_avx2.c
  src/kernels/p1_ikj_omp.c
  src/kernels/p2_blocked_ii_omp.c
  src/kernels/p3_blocked_i_omp.c
  src/kernels/p4_micro_jr_omp.c
  src/kernels/p5_micro_pack_omp.c
  src/kernels/p6_micro_pieces_omp.c
  src/kernels/p7_micro_weighted_omp.c
  src/ref/openblas.c)
gemm_configure(gemm)
target_link_libraries(gemm PRIVATE PkgConfig::OPENBLAS)
# The harness stays serial in autopar builds: GCC parallelized the inner loop of its double
# reference check, which then forked N^2 times (47 min for one N=2048 check on 32 threads).
# The timed code is unaffected: it only calls the kernels. Polly leaves the harness serial anyway.
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/harness/bench.c PROPERTIES COMPILE_OPTIONS -ftree-parallelize-loops=1)
endif()

# v6 uses AVX2 intrinsics, which -O0 without -march=native can't compile
if(GEMM_VARIANT STREQUAL "O0")
  set_source_files_properties(src/kernels/v6_micro_avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# Correctness, including sizes where the last block is a partial tile
if(GEMM_CONST_N)
  target_compile_definitions(gemm PRIVATE GEMM_CONST_N=${GEMM_CONST_N})
  foreach(k ikj ikj_blocked micro)
    add_test(NAME check_${k}_const COMMAND gemm ${k} ${GEMM_CONST_N} 256)
  endforeach()
else()
  foreach(k ijk ikj ikj_blocked ikj_packed micro micro_avx2 openblas
          ikj_omp blocked_ii_omp blocked_i_omp micro_jr_omp micro_pack_omp micro_pieces_omp micro_weighted_omp)
    foreach(n 7 33 100 700) # 700: more than one row block (672)
      add_test(NAME check_${k}_${n} COMMAND gemm ${k} ${n} 16)
    endforeach()
  endforeach()
endif()
