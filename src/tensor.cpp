#include "tensor.hpp"
#include <stdexcept>
#include <utility>

namespace engine {
    std::vector<size_t> compute_strides(const std::vector<size_t>& shape){ //Check valid shape +Calculate strides
        if (shape.empty()){ //check if shape_ is empty
                throw std::invalid_argument("Shape is empty.");
            }
            for (size_t s:shape){
               if (s == 0){
                throw std::invalid_argument("Shape value cannot be 0.");
               }
        }
        std::vector<size_t> strides(shape.size());
        strides[strides.size() - 1] = 1;
        for(size_t i = shape.size() - 1; i>0; i--){  // i - 1 never goes below 0 -> prevent infinite loop
            strides[i - 1] = strides[i] * shape[i];   
        }
        return strides;
    }
    Tensor::Tensor(std::vector<size_t> shape) // Tensor:: says which class this obj belongs to
        : shape_(std::move(shape)){ // Builds shape direectly into shape_
            strides_ = compute_strides(shape_);
            data_.resize(shape_[0] * strides_[0]); // num "pages" * spots per page
        }
    Tensor::Tensor(std::vector<size_t> shape, std::vector<float> data)
        : shape_(std::move(shape)), data_(std::move(data)){
          strides_ = compute_strides(shape_);  
          if (data_.size() != shape_[0] * strides_[0]){
            throw std::invalid_argument("Data is not the correct length.");
          }
        }
    const std::vector<size_t>& Tensor::shape() const{
        return shape_;
    }
    const std::vector<size_t>& Tensor::strides() const{
        return strides_;
    }
    size_t Tensor::ndim() const{
        return shape_.size();
    }
    size_t Tensor::numel() const{
        return data_.size();
    }
    float* Tensor::data(){
        return data_.data();
    }
    const float* Tensor::data() const{
        return data_.data();
    }

}
