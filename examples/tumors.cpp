#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include "csv.h"
#include "losses.h"
#include "models.h"

int main(int argc, char** argv) {
  try {
    auto rows = readCSV(argc > 1 ? argv[1] : "data/Tumors.csv");
    if (rows.empty() || rows[0] != vector<string>{"size_cm", "type"})
      throw runtime_error("Expected CSV header: size_cm,type");

    vector<double> sizes, labels;
    vector<vector<size_t>> groups(2);
    for (size_t i = 1; i < rows.size(); ++i) {
      try {
        const auto& row = rows[i];
        if (row.size() != 2) throw invalid_argument("Expected two columns");
        size_t used = 0;
        double size = stod(row[0], &used);
        if (used != row[0].size() || !isfinite(size) || size <= 0)
          throw invalid_argument("Size must be a positive finite number");
        if (row[1] != "benign" && row[1] != "malignant")
          throw invalid_argument("Type must be benign or malignant");
        int label = row[1] == "malignant" ? 1 : 0;
        groups[label].push_back(sizes.size());
        sizes.push_back(size);
        labels.push_back(label);
      } catch (const exception& error) {
        throw runtime_error("CSV row " + to_string(i + 1) + ": " + error.what());
      }
    }

    // Split each class separately so both sets contain both classes.
    vector<size_t> train, test;
    mt19937 rng(42);
    for (auto& group : groups) {
      if (group.size() < 2) throw runtime_error("Need at least two samples per type");
      shuffle(group.begin(), group.end(), rng);
      size_t split = group.size() * 4 / 5;
      train.insert(train.end(), group.begin(), group.begin() + split);
      test.insert(test.end(), group.begin() + split, group.end());
    }

    // Fit normalization using only training samples.
    double mean = 0, variance = 0;
    for (size_t i : train) mean += sizes[i] / train.size();
    for (size_t i : train) variance += pow(sizes[i] - mean, 2) / train.size();
    double scale = sqrt(variance);
    if (scale == 0) scale = 1;
    vector<vector<double>> x_train, x_test;
    vector<double> y_train, y_test;
    for (size_t i : train) {
      x_train.push_back({(sizes[i] - mean) / scale});
      y_train.push_back(labels[i]);
    }
    for (size_t i : test) {
      x_test.push_back({(sizes[i] - mean) / scale});
      y_test.push_back(labels[i]);
    }

    double weight = 0, bias = 0;
    double initialLoss = logisticLossFunction({weight}, bias, x_train, y_train);
    // Binary cross-entropy gradients use sigmoid predictions, not linear ones.
    for (int step = 0; step < 5000; ++step) {
      double dw = 0, db = 0;
      for (size_t i = 0; i < x_train.size(); ++i) {
        double error = logisticFunction(weight, bias, x_train[i][0]) - y_train[i];
        dw += error * x_train[i][0];
        db += error;
      }
      weight -= 0.1 * dw / x_train.size();
      bias -= 0.1 * db / x_train.size();
    }
    double trainLoss = logisticLossFunction({weight}, bias, x_train, y_train);
    double testLoss = logisticLossFunction({weight}, bias, x_test, y_test);
    if (!isfinite(trainLoss) || !isfinite(testLoss) || trainLoss > initialLoss)
      throw runtime_error("Training produced invalid or increased loss");

    size_t correct = 0;
    for (size_t i = 0; i < x_test.size(); ++i) {
      double probability = logisticFunction(weight, bias, x_test[i][0]);
      if (!isfinite(probability)) throw runtime_error("Invalid prediction");
      correct += (probability >= 0.5) == (y_test[i] == 1);
    }
    cout << fixed << setprecision(4)
         << "Training samples: " << train.size() << "\nTesting samples: " << test.size()
         << "\nInitial training loss: " << initialLoss
         << "\nFinal training loss: " << trainLoss << "\nTest loss: " << testLoss
         << "\nTest accuracy: " << 100.0 * correct / test.size() << "%\n"
         << "Weight (standardized size): " << weight << "\nBias: " << bias
         << "\n\nSize (cm) | Actual | P(malignant) | Predicted (threshold 0.5)\n";
    for (size_t i = 0; i < test.size(); ++i) {
      double probability = logisticFunction(weight, bias, x_test[i][0]);
      cout << sizes[test[i]] << " | " << (y_test[i] == 1 ? "malignant" : "benign")
           << " | " << probability << " | "
           << (probability >= 0.5 ? "malignant" : "benign") << '\n';
    }
  } catch (const exception& error) {
    cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
