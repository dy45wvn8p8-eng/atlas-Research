# Build target for the ATLAS autotuning search engine, cost modeling, and profiling runner.
add_library(atlas_autotuning STATIC
    search/grid_search.cpp
    search/evolutionary_search.cpp
    modeling/analytical_roofline.cpp
    measurement/profiler_runner.cpp
    measurement/hardware_counters.cpp
    measurement/tuning_database.cpp
    validation/reference_runner.cpp
    validation/numerical_checker.cpp
)
target_link_libraries(atlas_autotuning PUBLIC atlas_compiler atlas_backends atlas_runtime)
