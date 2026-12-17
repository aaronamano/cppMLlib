#include "models.h"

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