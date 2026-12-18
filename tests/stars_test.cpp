#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include "csv.h"
#include "models.h"
#include "losses.h"

// Build: clang++ -std=c++17 stars_test.cpp models.cpp losses.cpp csv.cpp -o /tmp/stars_test
// Run: /tmp/stars_test [Stars.csv]
int main(int argc, char** argv) {
  try {
    auto rows = readCSV(argc > 1 ? argv[1] : "Stars.csv");
    vector<vector<double>> features;
    vector<int> labels;
    vector<vector<size_t>> groups(6);
    for (size_t i = 1; i < rows.size(); ++i) {
      if (rows[i].size() != 7) throw std::runtime_error("Expected seven CSV columns");
      vector<double> x;
      for (int j = 0; j < 4; ++j) {
        size_t used;
        double value = std::stod(rows[i][j], &used);
        if (used != rows[i][j].size() || !std::isfinite(value))
          throw std::runtime_error("Invalid numeric feature");
        x.push_back(value);
      }
      size_t used;
      int label = std::stoi(rows[i][6], &used);
      if (used != rows[i][6].size() || label < 0 || label > 5)
        throw std::runtime_error("Invalid star type");
      groups[label].push_back(features.size());
      features.push_back(x);
      labels.push_back(label);
    }
    vector<size_t> train, test;
    std::mt19937 rng(42);
    for (auto& group : groups) {
      if (group.size() < 5) throw std::runtime_error("Need at least five rows per type");
      std::shuffle(group.begin(), group.end(), rng);
      size_t split = group.size() * 4 / 5;
      train.insert(train.end(), group.begin(), group.begin() + split);
      test.insert(test.end(), group.begin() + split, group.end());
    }
    vector<double> mean(4), scale(4);
    for (size_t i : train)
      for (int j = 0; j < 4; ++j) mean[j] += features[i][j] / train.size();
    for (size_t i : train)
      for (int j = 0; j < 4; ++j) scale[j] += std::pow(features[i][j] - mean[j], 2) / train.size();
    for (double& s : scale) { s = std::sqrt(s); if (s == 0) s = 1; }
    vector<vector<double>> x_train, x_test;
    for (size_t i = 0; i < features.size(); ++i)
      for (int j = 0; j < 4; ++j) features[i][j] = (features[i][j] - mean[j]) / scale[j];
    for (size_t i : train) x_train.push_back(features[i]);
    for (size_t i : test) x_test.push_back(features[i]);

    auto require = [](bool ok, const char* message) {
      if (!ok) throw std::runtime_error(message);
    };
    require(logisticFunction(0, 0, 1) == 0.5, "Scalar sigmoid at zero failed");
    require(logisticFunction(1, 0, 2) > logisticFunction(1, 0, 1), "Sigmoid monotonicity failed");
    require(std::abs(logisticFunction(2, -1, 3) - multiLogisticFunction({2}, -1, {3})) < 1e-12,
            "Scalar/vector sigmoid mismatch");
    require(std::isfinite(logisticLossFunction({0}, 1000, {{0}}, {0})) &&
            std::isfinite(logisticLossFunction({0}, -1000, {{0}}, {1})), "Extreme loss is nonfinite");
    std::cout << "Function checks passed. Train: " << train.size() << ", test: " << test.size()
              << "\nEach target type = 1; all other types = 0. Threshold: 0.5\n"
              << "Type | Initial loss | Train loss | Test loss | Accuracy | Precision | Recall | TP FP TN FN\n"
              << std::fixed << std::setprecision(4);
    for (int target = 0; target < 6; ++target) {
      vector<double> y_train, y_test;
      for (size_t i : train) y_train.push_back(labels[i] == target);
      for (size_t i : test) y_test.push_back(labels[i] == target);
      vector<double> w(4, 0);
      double b = 0;
      double initial = logisticLossFunction(w, b, x_train, y_train);
      require(std::abs(initial - std::log(2.0)) < 1e-12, "Zero-weight loss failed");
      // Binary cross-entropy gradient: (sigmoid(w*x+b) - y) * x.
      for (int step = 0; step < 10000; ++step) {
        vector<double> dw(4, 0);
        double db = 0;
        for (size_t i = 0; i < x_train.size(); ++i) {
          double error = multiLogisticFunction(w, b, x_train[i]) - y_train[i];
          db += error;
          for (int j = 0; j < 4; ++j) dw[j] += error * x_train[i][j];
        }
        b -= 0.1 * db / x_train.size();
        for (int j = 0; j < 4; ++j) w[j] -= 0.1 * dw[j] / x_train.size();
      }
      double training = logisticLossFunction(w, b, x_train, y_train);
      double testing = logisticLossFunction(w, b, x_test, y_test);
      require(std::isfinite(training) && training < initial && std::isfinite(testing),
              "Training failed to reduce loss");
      int tp = 0, fp = 0, tn = 0, fn = 0;
      for (size_t i = 0; i < x_test.size(); ++i) {
        double p = multiLogisticFunction(w, b, x_test[i]);
        require(std::isfinite(p) && p >= 0 && p <= 1, "Invalid probability");
        if (p >= 0.5) { if (y_test[i]) ++tp; else ++fp; }
        else { if (y_test[i]) ++fn; else ++tn; }
      }
      std::cout << target << " | " << initial << " | " << training << " | " << testing
                << " | " << double(tp + tn) / test.size()
                << " | " << (tp + fp ? double(tp) / (tp + fp) : 0)
                << " | " << double(tp) / (tp + fn)
                << " | " << tp << ' ' << fp << ' ' << tn << ' ' << fn << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
