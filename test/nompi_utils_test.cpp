/*
 * Copyright (c) 2024 University of Michigan
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of this
 * software and associated documentation files (the “Software”), to deal in the Software
 * without restriction, including without limitation the rights to use, copy, modify,
 * merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be included in all copies or
 * substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
 * PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
 * FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <thread>

#include "green/utils/timing.h"
#include "green/utils/mpi_shared.h"

TEST_CASE ("Test Context without MPI_Init") {
  REQUIRE(green::utils::context().global_rank == 0);
  REQUIRE(green::utils::context().global_size == 1);
  REQUIRE(green::utils::context().node_rank == 0);
  REQUIRE(green::utils::context().node_size == 1);
  REQUIRE(green::utils::context().internode_rank == 0);
  REQUIRE(green::utils::context().internode_size == 1);
}

TEST_CASE("Window size without MPI_Init") {
  REQUIRE_THROWS_AS(green::utils::mpi_context(MPI_COMM_WORLD, -1), green::utils::mpi_communicator_error);
  REQUIRE(green::utils::mpi_context(MPI_COMM_WORLD, 2).window_size == 1);
}
