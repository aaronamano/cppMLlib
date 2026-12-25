# C++ ML Library
I'm gonna build my own machine learning library using C++.

# Features
## Regression
- [x] linear regression function (one feature)
- [x] linear regression function (multiple features)
- [ ] polynomial regression
- [x] gradient descent (one feature)
- [x] gradient descent (multiple features)
- [x] mean squared error loss function
## Classification
- [x] logistic regression
- [x] logistic regression loss function

## Miscellaneous
- [ ] softmax regression

# Compile and run instructions
Compile:
```bash
clang++ -std=c++17 -Iinclude examples/housing.cpp src/*.cpp -o build/housing
clang++ -std=c++17 -Iinclude examples/tumors.cpp src/*.cpp -o build/tumors
clang++ -std=c++17 -Iinclude tests/stars_test.cpp src/*.cpp -o build/stars_test
```

Run:
```bash
./build/housing
./build/tumors
./build/stars_test data/Stars.csv
```
