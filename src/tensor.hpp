#pragma once
#include <vector>
namespace engine{
    class Tensor{
        public:
            explicit Tensor(std::vector<size_t> shape); //constructor
            explicit Tensor(std::vector<size_t> shape, std::vector<float> data);

            const std::vector<size_t>& shape() const; //return a list w/o copying
            const std::vector<size_t>& strides() const;
            size_t ndim() const;
            size_t numel() const;

            float* data(); // Read and write
            const float* data() const; // read only
            float& at(const std::vector<size_t>& indices);
            const float& at(const std::vector<size_t>& indices) const;

            void reshape(std::vector<size_t> shape);

        private:
            std::vector<size_t> shape_; //list of size_t -> whole numbers 
            std::vector<size_t> strides_;
            std::vector<float> data_;


    };
}
ß
/*

const float& at(const std::vector<size_t>& indices) const;
//  1                 2                               3

┌──────────────┬───────────────────────┬───────────────────────────────────────┐
│     Spot     │ Who makes the promise │                Meaning                │
├──────────────┼───────────────────────┼───────────────────────────────────────┤
│ 1. Left      │ the caller            │ "I can't change what I get back"      │
├──────────────┼───────────────────────┼───────────────────────────────────────┤
│ 2. Parameter │ the method            │ "I won't change the list you gave me" │
├──────────────┼───────────────────────┼───────────────────────────────────────┤
│ 3. End       │ the method            │ "I won't change this tensor"          │
└──────────────┴───────────────────────┴───────────────────────────────────────┘
*/