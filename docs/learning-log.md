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

## 12/28: Greedy sampling and the generation loop (67/67 tests, ASan/UBSan clean)

_Written by Claude from my answers during the session, at my request. Lines marked (review) are ones I missed at first._

**1. What does `sample_greedy` do?**
`forward` returns one row of scores per token. Greedy takes the last row and returns the position of the biggest score, which is the next token's ID. The last row starts at `(shape[0] - 1) * shape[1]`.

**2. The bug I hit.**
I returned the slot in the whole buffer instead of the position within the last row, so I had to subtract `start`. The one-row tests missed it because `start` is 0 when there is only one row. (review)

**3. What if the first score is `NaN`?**
It returns 0. Every `>` comparison with `NaN` is false, so the best position never moves from where it started. (review)

**4. Greedy: good and bad?**
It's deterministic: the same prompt gives the same output, so it's easy to test against PyTorch. But the text gets repetitive, and it's the same story every time.

**5. Why count `added` instead of using `tokens.size() < n_new`?**
`tokens` already holds the prompt, so its size could reach `n_new` before anything is added.

**6. Why pass `tokens` by value?**
It's cheap to copy, and `generate` calls `push_back` on it, which `const&` wouldn't allow. (review)

**7. What does a KV cache save?**
Without one, every step runs all the old tokens again: a 3-token prompt plus 4 new tokens is 3+4+5+6 = 18. With one it's 3+1+1+1 = 6. It costs more memory. It's safe because a token only looks backward, so old keys and values never change. (review)
