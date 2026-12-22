cmake_minimum_required(VERSION 3.8)
project(maps)

find_package(ament_cmake REQUIRED)

# Install every map file dropped in this directory, whatever its format.
install(
  DIRECTORY ./
  DESTINATION share/${PROJECT_NAME}
  PATTERN "CMakeLists.txt" EXCLUDE
  PATTERN "package.xml" EXCLUDE
)

ament_package()
