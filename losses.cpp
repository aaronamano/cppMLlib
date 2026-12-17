#include "losses.h"
#include "models.h"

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
