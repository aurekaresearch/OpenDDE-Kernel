#pragma once
#include <memory>
#include <vector>
#include <map>
#include <string>
#include <cstdint>
#include "cif.hpp"
struct Field {
 std::string dtype;
 std::vector<int64_t> shape;
 std::shared_ptr<void> ptr;
 size_t bytes;
};
struct Job {
 std::string name;
 std::vector<mixed::Atom> atoms;
 std::map<std::string,Field> fields;
};
Job prepare(const char*,const char*,const char*,uint32_t);
