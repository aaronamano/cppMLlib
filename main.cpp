#include <iostream>
#include <vector>
#include "models.cpp"
#include "losses.cpp"
#include "optimizers.cpp"
#include "csv.cpp"
using namespace std;

int main()
{
  vector<vector<string>> data = readCSV("Housing.csv");

  for (const auto &row : data)
  {
    for (const auto &value : row)
    {
      cout << value << ' ';
    }
    cout << '\n';
  }

  return 0;
}