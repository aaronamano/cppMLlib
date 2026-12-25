#include "models.h"
#include <cmath>

double linearFunction(double w, double b, double x)
{
  return w * x + b;
}

double multiLinearFunction(vector<double> w, double b, vector<double> x){
  double res = b;
  for (int i = 0; i < x.size(); i++)
  {
    res += x[i] * w[i];
  }

  return res;

};

double logisticFunction(double w, double b, double x){
  double z = linearFunction(w, b, x);
  return 1 / (1 + exp(-z));
};

double multiLogisticFunction(vector<double> w, double b, vector<double> x){
  double z = multiLinearFunction(w, b, x);
  return 1 / (1 + exp(-z));
}
