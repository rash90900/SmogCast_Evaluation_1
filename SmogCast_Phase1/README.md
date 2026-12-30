# SmogCast (CC425 PDC, CCP-1) - Evaluation 1

Serial baseline and OpenMP version of the 48-hour smog forecast (one ensemble member).

## Files

* `src/smog.cpp` - serial baseline + OpenMP version (synthetic data)
* `src/smog_real.cpp` - same program with an option to use real PM2.5 data
* `Data/inflow.txt` - 48 real hourly PM2.5 values (ug/m3), one per line
* `report/SmogCast_Evaluation1.docx` - Phase 1 report

## Team

Muhammad Azan (F2023266599), Moiz (F2023266410), Zara (F2023266374)

## Machine

Intel Core i5-8250U, 4 cores / 8 logical processors, 8 GB RAM, Dev-C++ (TDM-GCC 4.9.2 64-bit)

## Build and run

Command line: `g++ -O2 -fopenmp -std=c++11 src/smog_real.cpp -o smog_real`

Dev-C++: add `-std=c++11 -O2 -fopenmp` to the compiler options and `-fopenmp` to the linker options, then Rebuild All and Run.

Type the tier (S or M), the number of threads and, for `smog_real`, `S` (synthetic) or `R` (real). For `R`, copy `Data/inflow.txt` into the same folder as the program.

The program runs serial and OpenMP 3 times each, keeps the minimum, checks that the results of every hour match, and saves:

* `run_<tier>_<data>.txt` - times and speedup
* `districts_<tier>_<data>.csv` - hourly district mean, maximum and exposure
* `hotspots_<tier>_<data>.csv` - hourly top-20 cells (row, column, value)

## Data

Our teacher asked us to take a dataset from online. We use the Beijing PM2.5 Data (hourly, 2010 to 2014), UCI Machine Learning Repository. Our copy: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pollution.csv

We use 48 consecutive hourly values (21 to 22 February 2011) only as the east-edge inflow. It is real measured data, not AI-generated. It is from Beijing, so it tests the program and is not a Lahore forecast. All other inputs come from our own formulas.

## Use of AI tools

We used Claude (Anthropic). We asked it to help write Phase 1, to review the report against the CCP document, to add the hourly top-20 output to the code, and to update the report and this README.

