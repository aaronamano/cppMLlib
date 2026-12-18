#pragma once
#include <vector>
using namespace std;

pair<double, double> gradientFunction(double w, double b, vector<double> x_data, vector<double> y_data);
pair<double, double> gradientDescent(double w, double b, vector<double> x_data, vector<double> y_data, double learningRate, int iterations);
pair<vector<double>, double> multiGradientFunction(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data);
pair<vector<double>, double> multiGradientDescent(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data, double learningRate, int iterations, int logEvery = 0);