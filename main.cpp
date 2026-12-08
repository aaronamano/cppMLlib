#include <iostream>
#include <utility>
using namespace std;

double linearFunction(double w, double b, double x);
double meanSquaredError(double w, double b, double x_data[], double y_data[], int m);
pair<double, double> gradientFunction(double w, double b, double x_data[], double y_data[], int m);
pair<double, double> gradientDescent(double w, double b, double x_data[], double y_data[], double learningRate, int iterations, int m);

int main()
{
  double x_data[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
  double y_data[] = {100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0};

  int m = sizeof(x_data) / sizeof(x_data[0]);

  cout << "Number of samples: " << m << '\n';
  cout << "Cost with w=100, b=0 (expected 0): "
       << meanSquaredError(100, 0, x_data, y_data, m)
       << "\n\n";

  auto parameters = gradientDescent(0, 0, x_data, y_data, 0.01, 10000, m);

  double w = parameters.first;
  double b = parameters.second;

  cout << "\nFinal w: " << w << " (expected approximately 100)\n";
  cout << "Final b: " << b << " (expected approximately 0)\n";
  cout << "Final cost: "
       << meanSquaredError(w, b, x_data, y_data, m) << '\n';

  cout << "\nPredictions:\n";
  for (int i = 0; i < m; i++)
  {
    cout << "x: " << x_data[i]
         << " | predicted: " << linearFunction(w, b, x_data[i])
         << " | expected: " << y_data[i] << '\n';
  }
  return 0;
}

double linearFunction(double w, double b, double x)
{
  return w * x + b;
}

double meanSquaredError(double w, double b, double x_data[], double y_data[], int m)
{
  double sum = 0;

  for (int i = 0; i < m; i++)
  {
    double error = linearFunction(w, b, x_data[i]) - y_data[i];
    sum += error * error;
  }

  return sum / (2.0 * m);
}

pair<double, double> gradientFunction(double w, double b, double x_data[], double y_data[], int m)
{
  // partial derivative of cost function meanSquaredError() with respect to w
  double djDw = 0;
  // partial derivative of cost function meanSquaredError() with respect to b
  double djDb = 0;

  for (int i = 0; i < m; i++)
  {
    double error = linearFunction(w, b, x_data[i]) - y_data[i];
    djDw += error * x_data[i];
    djDb += error;
  }

  return {djDw / m, djDb / m};
}

pair<double, double> gradientDescent(double w, double b, double x_data[], double y_data[], double learningRate, int iterations, int m)
{
  cout << "Initial cost: " << meanSquaredError(w, b, x_data, y_data, m) << '\n';

  for (int i = 0; i < iterations; i++)
  {
    auto gradients = gradientFunction(w, b, x_data, y_data, m);

    w = w - (learningRate * gradients.first);
    b = b - (learningRate * gradients.second);

    if ((i + 1) % 1000 == 0)
    {
      cout << "Iteration: " << i + 1
           << " | w: " << w
           << " | b: " << b
           << " | cost: "
           << meanSquaredError(w, b, x_data, y_data, m)
           << '\n';
    }
  }

  return {w, b};
}