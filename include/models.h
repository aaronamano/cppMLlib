#pragma once
#include <vector>
using namespace std;

double linearFunction(double w, double b, double x);
double multiLinearFunction(vector<double> w, double b, vector<double> x);
double logisticFunction(double w, double b, double x);
double multiLogisticFunction(vector<double> w, double b, vector<double> x);