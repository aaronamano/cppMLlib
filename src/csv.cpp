#include "csv.h"
#include <fstream>
#include <sstream>
#include <stdexcept>

vector<vector<string>> readCSV(const string &filename)
{
  ifstream file(filename);
  if (!file.is_open())
  {
    throw runtime_error("Cannot open " + filename);
  }

  vector<vector<string>> data;
  string line;

  while (getline(file, line)) {
        if (!line.empty() && line.back() == '\r'){
            line.pop_back();
        }

        stringstream stream(line);
        vector<string> row;
        string cell;

        while (getline(stream, cell, ',')) {
            row.push_back(cell);
        }

        data.push_back(row);
    }

    return data;
};