#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <vector>
#include "models.h"
#include "losses.h"
#include "optimizers.h"
#include "csv.h"
using namespace std;

int main()
{
  try {
    auto data = readCSV("data/Housing.csv");
    vector<vector<double>> x_data;
    vector<double> y_data;

    for (size_t i = 1; i < data.size(); ++i) {
      const auto& row = data[i];
      auto number = [&](size_t column) {
        try {
          const string& cell = row.at(column);
          size_t consumed = 0;
          double value = stod(cell, &consumed);
          if (!isfinite(value) || cell.find_first_not_of(" \t\r", consumed) != string::npos)
            throw invalid_argument("Invalid number");
          return value;
        } catch (const exception&) {
          throw runtime_error("Invalid or missing value at CSV row " +
                              to_string(i + 1) + ", column " + to_string(column + 1));
        }
      };
      double price = number(0);
      x_data.push_back({number(2), number(3), number(4)});
      y_data.push_back(price);
    }

    if (x_data.size() < 2)
      throw runtime_error("Need at least two rows for a train/test split");

    // Shuffle indices so each feature row stays paired with its target.
    vector<size_t> indices(x_data.size());
    iota(indices.begin(), indices.end(), 0);
    mt19937 generator(42);
    shuffle(indices.begin(), indices.end(), generator);
    size_t trainingSize = x_data.size() * 4 / 5;
    vector<vector<double>> x_train, x_test;
    vector<double> y_train, y_test;
    for (size_t i = 0; i < indices.size(); ++i) {
      size_t index = indices[i];
      if (i < trainingSize) {
        x_train.push_back(x_data[index]);
        y_train.push_back(y_data[index]);
      } else {
        x_test.push_back(x_data[index]);
        y_test.push_back(y_data[index]);
      }
    }

    vector<double> weights(3, 0.0);
    double initialCost = multiMeanSquaredError(weights, 0, x_train, y_train);
    cout << fixed << setprecision(2);
    auto parameters = multiGradientDescent(weights, 0, x_train, y_train, 0.01, 1000, 50);
    weights = parameters.first;
    double bias = parameters.second;
    double finalCost = multiMeanSquaredError(weights, bias, x_train, y_train);
    if (!isfinite(finalCost) || finalCost >= initialCost)
      throw runtime_error("Training failed to reduce cost to a finite value");

    double testCost = multiMeanSquaredError(weights, bias, x_test, y_test);
    if (!isfinite(testCost))
      throw runtime_error("Nonfinite test cost");

    cout << fixed << setprecision(2);
    cout << "Training samples: " << x_train.size() << '\n'
         << "Testing samples: " << x_test.size() << '\n'
         << "Initial training cost (half MSE): " << initialCost << '\n'
         << "Final training cost (half MSE): " << finalCost << '\n'
         << "Training RMSE: " << sqrt(2 * finalCost) << '\n'
         << "Testing RMSE: " << sqrt(2 * testCost) << "\n\n"
         << "Bedrooms weight: " << weights[0] << '\n'
         << "Bathrooms weight: " << weights[1] << '\n'
         << "Stories weight: " << weights[2] << '\n'
         << "Bias: " << bias << "\n\n";

    cout << "Test predictions:\nBedrooms Bathrooms Stories | Actual price | Predicted price\n";
    for (size_t i = 0; i < x_test.size() && i < 10; ++i) {
      double prediction = multiLinearFunction(weights, bias, x_test[i]);
      if (!isfinite(prediction))
        throw runtime_error("Nonfinite prediction");
      cout << x_test[i][0] << ' ' << x_test[i][1] << ' ' << x_test[i][2]
           << " | " << y_test[i] << " | " << prediction << '\n';
    }
  } catch (const exception& error) {
    cerr << "Error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
