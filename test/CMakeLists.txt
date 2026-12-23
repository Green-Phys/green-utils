project(utils_test)

Include(FetchContent)

FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0 # or a later release
)

FetchContent_MakeAvailable(Catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)


add_executable(nompi_utils_test nompi_utils_test.cpp)
target_link_libraries(nompi_utils_test
        PRIVATE
        Catch2::Catch2WithMain
        GREEN::UTILS)

add_executable(utils_test utils_test.cpp main_test.cpp)
target_link_libraries(utils_test
        PRIVATE
        Catch2::Catch2
        GREEN::UTILS)

add_executable(mpi_utils_test mpi_utils_test.cpp
        main_test.cpp)
target_link_libraries(mpi_utils_test
        PRIVATE
        Catch2::Catch2
        GREEN::UTILS)


include(CTest)
include(Catch)
catch_discover_tests(utils_test)
catch_discover_tests(nompi_utils_test)

# The MPI tests need at least 2 ranks: they emulate a node with 2 devices.
# The environment lets Open MPI 4 and 5 start more ranks than there are cores.
foreach (ranks 2 4)
    add_test(NAME mpi_utils_test_${ranks}_ranks
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:mpi_utils_test> ${MPIEXEC_POSTFLAGS})
    set_tests_properties(mpi_utils_test_${ranks}_ranks PROPERTIES
            PROCESSORS ${ranks}
            TIMEOUT 120
            ENVIRONMENT "OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
endforeach ()
