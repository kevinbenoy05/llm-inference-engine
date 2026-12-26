# Learning Log

## 12/22: Tensor header

**1. Why is reshape basically free?**
The floats never move in memory. It's the same array before and after. Only the shape and the strides change.

**2. In `const float& at(const std::vector<size_t>& indices) const;`, what does each `const` do?**

| Spot | Who makes the promise | Meaning |
|---|---|---|
| 1. Left | the caller | "I can't change what I get back" |
| 2. Parameter | the method | "I won't change the list you gave me" |
| 3. End | the method | "I won't change this tensor" |

**3. Why does the class compute the strides instead of the caller?**
If the caller passed strides that didn't match the shape, or forgot to update them after the shape changed, we'd get errors. So the class does it, and they update automatically.

## 12/25: Tensor class finished (13/13 tests, ASan/UBSan clean)

_Tidied by Claude from my answers during the session. Lines marked (review) are ones I missed at first._

**1. How do you compute strides?**
The last stride is 1. Every other stride is the next dimension's stride times the next dimension's size, so you fill them in from the back. `{5, 2, 3}` gives `{6, 3, 1}`: moving to the next page skips 2x3 = 6 floats.

**2. `data_(data)` vs `data_(std::move(data))`?**
The first makes a deep copy, which can be expensive. The second reassigns the pointer to `data_` without touching the floats.

**3. What confused me: use-after-move.**
After `std::move(shape)`, `shape` is empty in practice, so I have to use `shape_`. It still compiles, because a moved-from vector is a valid object. (review)

**4. Why check each index instead of just the final offset?**
For shape `{2, 3}`, `at({0, 3})` lands on slot 3, which is a real float but the wrong one. ASan can't catch it, because slot 3 is inside the buffer. (review)

**5. Why did copy and move work without me writing any code?**
Rule of Zero: the compiler generates them field by field, and `std::vector` manages its own memory. (review) With a raw `float*`, the copy would be shallow: both tensors point to the same memory, and it gets freed twice.
