#include "models.h"
#include "losses.h"
#include "optimizers.h"
#include <iostream>
using namespace std;

pair<double, double> gradientFunction(double w, double b, vector<double> x_data, vector<double> y_data)
{
  // partial derivative of cost function meanSquaredError() with respect to w
  double djDw = 0;
  // partial derivative of cost function meanSquaredError() with respect to b
  double djDb = 0;

  for (int i = 0; i < x_data.size(); i++)
  {
    double error = linearFunction(w, b, x_data[i]) - y_data[i];
    djDw += error * x_data[i];
    djDb += error;
  }

  return {djDw / x_data.size(), djDb / x_data.size()};
}

pair<double, double> gradientDescent(double w, double b, vector<double> x_data, vector<double> y_data, double learningRate, int iterations)
{
  for (int i = 0; i < iterations; i++)
  {
    auto gradients = gradientFunction(w, b, x_data, y_data);

    w -= learningRate * gradients.first;
    b -= learningRate * gradients.second;
  }

  return {w, b};
}

pair<vector<double>, double> multiGradientFunction(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data){
  // create a vector where all the partial derivative weights are initialized to 0
  vector<double> djDw(w.size(), 0);
  // initialize partial derivative b to 0
  double djDb = 0;

  for (int i = 0; i < x_data.size(); i++)
  {
    double error = multiLinearFunction(w, b, x_data[i]) - y_data[i];

    for (int j = 0; j < w.size(); j++)
    {
      djDw[j] += error * x_data[i][j];
    }
    
    djDb += error;
  }

  for (int i = 0; i < djDw.size(); i++)
  {
    djDw[i] = djDw[i] / x_data.size();
  }
  
  djDb = djDb / x_data.size();
  

  return {djDw, djDb};
  

};

pair<vector<double>, double> multiGradientDescent(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data, double learningRate, int iterations, int logEvery){
  for (int i = 0; i < iterations; i++)
  {
    auto gradients = multiGradientFunction(w, b, x_data, y_data);

    for (int i = 0; i < w.size(); i++)
    {
      w[i] -= learningRate * gradients.first[i];
    }
    
    b -= learningRate * gradients.second;
    if (logEvery > 0 && (i + 1) % logEvery == 0) {
      cout << "Iteration " << i + 1
           << " | Training loss (half MSE): "
           << multiMeanSquaredError(w, b, x_data, y_data) << '\n';
    }
  }

  return {w, b};
};