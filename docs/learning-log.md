12/22: Tensor Header
1. Why is reshape basically free?
Reshape is basically free because when you update the shape, the only thing that you would have to change is the shape array. Meaning when you change the shape, that means you change how many steps it takes to change each row and each dimension, right? And there's still an n number of dimensions and you'd only be changing the shapes, so you don't be adding or removing anything. So it is essentially free 
Correction: The correction for the first one is the floats will never move in the memory because it's the same. That's why the floats will never move. The floats stay the same. It's the same array, so that will change. So that's essentially why it's free. This thing stays the same, but then the dimensions, the shape, and then the strides might change.
2. In const float& at(const std::vector<size_t>& indices) const;, what does each const do?
If you put it in the left, the caller makes the promise that it won't change what gets returned. And then if you have it in the parameter, that means the method won't change the list that you gave it. And then the end will mean that the method won't change anything in the class itself 
3. Why does the class compute the strides instead of the caller?
The class computes the strides because it's a data field in the class, and it should change when the shape changes as well. Rather than the caller having to manually call it, you might as well just have it done automatically 
Correction: And for the third one, if the caller passed strides and it didn't match the shape, then that would be an error and it might mess up whatever things we're doing. So you'd have to do it in the caller so that it updates automatically

Const position key: 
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