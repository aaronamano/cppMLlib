#include "losses.h"
#include "models.h"
#include <cmath>

double meanSquaredError(double w, double b, vector<double> x_data, vector<double> y_data)
{
  double sum = 0;

  for (int i = 0; i < x_data.size(); i++)
  {
    double error = linearFunction(w, b, x_data[i]) - y_data[i];
    sum += error * error;
  }

  return sum / (2.0 * x_data.size());
}

double multiMeanSquaredError(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data)
{
  double sum = 0;
  for (int i = 0; i < x_data.size(); i++)
  {
    double error = multiLinearFunction(w, b, x_data[i]) - y_data[i];
    sum += error * error;
  }
  return sum / (2.0 * x_data.size());
}

double logisticLossFunction(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data)
{
  double sum = 0.0;
  double p;
  double y;
  const double epsilon = 1e-15;

  for (int i = 0; i < x_data.size(); i++)
  {
    p = multiLogisticFunction(w, b, x_data[i]);

    if (p < epsilon)
      p = epsilon;
    else if (p > 1.0 - epsilon)
      p = 1.0 - epsilon;

    y = y_data[i];
    sum += y * log(p) + (1 - y) * log(1 - p);
  }

  return -sum / x_data.size();
};
