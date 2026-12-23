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

