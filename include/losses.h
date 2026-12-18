#pragma once
#include <vector>
using namespace std;

double meanSquaredError(double w, double b, vector<double> x_data, vector<double> y_data);
double multiMeanSquaredError(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data);
double logisticLossFunction(vector<double> w, double b, vector<vector<double>> x_data, vector<double> y_data);