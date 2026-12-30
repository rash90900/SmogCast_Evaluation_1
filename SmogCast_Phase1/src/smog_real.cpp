
#include <iostream>
#include <fstream>   
#include <string>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>
using namespace std;


const int TOPK = 20;
const int PER_HOUR = 9 * 3 + 2 + TOPK * 2;

const double K = 50.0;       
const double LAMBDA = 1e-5;   
const int ND = 9;             
vector<double> realIn;        
bool useReal = false;         


void simulate(int N, double dx, bool par, int threads, vector<double>& res,
              double& tTotal, double& tStencil, int& stepsPerHour, double& dt) {
    
    double dtMax = 0.9 / ((3.0 + 3.0) / dx + 4.0 * K / (dx * dx));
    stepsPerHour = (int)ceil(3600.0 / dtMax);
    dt = 3600.0 / stepsPerHour;
    int n2 = N * N;
    vector<double> cur(n2, 0.0), nxt(n2, 0.0), src(n2), pop(n2);   
    vector<int> dist(n2);
    for (int i = 0; i < N; i++)          
        for (int j = 0; j < N; j++) {
            int id = i * N + j;
            double x = (double)j / N, y = (double)i / N;
            dist[id] = (i * 3 / N) * 3 + (j * 3 / N);
            src[id] = 2e-4 * (1.0 + sin(12 * x) * cos(9 * y));
            pop[id] = 1000.0 * exp(-8.0 * ((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5)));
        }
    vector<int> idx(n2);                  
    res.clear();
    res.reserve(48 * PER_HOUR + 1);
    double sum[ND], mx[ND], ex[ND], cnt[ND];
    double c150 = 0, c250 = 0;
    tStencil = 0;
    double start = omp_get_wtime();
    for (int h = 0; h < 48; h++) {
        double u = -2.5 - 0.5 * sin(0.2 * h);      
        double v = 1.5 * sin(0.13 * h);
        double inflow = 200.0 + 150.0 * sin(0.15 * h);   
        if (useReal) inflow = realIn[h];                 
        double up = max(u, 0.0), um = min(u, 0.0), vp = max(v, 0.0), vm = min(v, 0.0);
        for (int s = 0; s < stepsPerHour; s++) {
            double a = omp_get_wtime();
            
            #pragma omp parallel for num_threads(threads) if(par)
            for (int i = 1; i < N - 1; i++)
                for (int j = 1; j < N - 1; j++) {
                    int id = i * N + j;
                    double c = cur[id];
                    double lap = (cur[id + 1] + cur[id - 1] + cur[id + N] + cur[id - N] - 4.0 * c) / (dx * dx);
                    double adv = up * (c - cur[id - 1]) / dx + um * (cur[id + 1] - c) / dx
                               + vp * (c - cur[id - N]) / dx + vm * (cur[id + N] - c) / dx;   
                    nxt[id] = c + dt * (K * lap - adv - LAMBDA * c + src[id]);
                }
            tStencil += omp_get_wtime() - a;
            
            for (int i = 0; i < N; i++) { nxt[i * N] = nxt[i * N + 1]; nxt[i * N + N - 1] = inflow; }
            for (int j = 0; j < N - 1; j++) { nxt[j] = nxt[N + j]; nxt[(N - 1) * N + j] = nxt[(N - 2) * N + j]; }
            cur.swap(nxt);               
        }

        
        for (int d = 0; d < ND; d++) { sum[d] = 0; mx[d] = -1e300; ex[d] = 0; cnt[d] = 0; }
        c150 = c250 = 0;
        for (int id = 0; id < n2; id++) {
            int d = dist[id];
            sum[d] += cur[id]; cnt[d] += 1; ex[d] += cur[id] * pop[id];
            if (cur[id] > mx[d]) mx[d] = cur[id];
            if (cur[id] > 150.0) c150++;
            if (cur[id] > 250.0) c250++;
        }
        
        for (int id = 0; id < n2; id++) idx[id] = id;
        partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int p, int q) {
            return cur[p] > cur[q] || (cur[p] == cur[q] && p < q);
        });
        
        for (int d = 0; d < ND; d++) { res.push_back(sum[d] / cnt[d]); res.push_back(mx[d]); res.push_back(ex[d]); }
        res.push_back(c150); res.push_back(c250);
        for (int k = 0; k < TOPK; k++) { res.push_back(cur[idx[k]]); res.push_back(idx[k]); }
    }
    double total = 0;
    for (int id = 0; id < n2; id++) total += cur[id];
    tTotal = omp_get_wtime() - start;
    res.push_back(total);
}


void saveResults(const vector<double>& res, int N, const string& tag) {
    ofstream d(("districts_" + tag + ".csv").c_str()), t(("hotspots_" + tag + ".csv").c_str());
    d << "hour,district,mean,max,exposure\n";
    t << "hour,rank,row,col,pm25\n";
    for (int h = 0; h < 48; h++) {
        const double* p = &res[h * PER_HOUR];
        for (int k = 0; k < ND; k++)
            d << h + 1 << ',' << k + 1 << ',' << p[3 * k] << ',' << p[3 * k + 1] << ',' << p[3 * k + 2] << '\n';
        for (int k = 0; k < TOPK; k++) {
            int id = (int)p[ND * 3 + 2 + 2 * k + 1];
            t << h + 1 << ',' << k + 1 << ',' << id / N << ',' << id % N << ',' << p[ND * 3 + 2 + 2 * k] << '\n';
        }
    }
}

int main() {
    char tier; int threads; char mode;
    cout << "Tier (S = 120x120, M = 480x480): "; cin >> tier;
    cout << "Number of threads for OpenMP: "; cin >> threads;
    cout << "Data (S = synthetic, R = real inflow from inflow.txt): "; cin >> mode;   
    if (mode == 'R' || mode == 'r') {                                                   
        ifstream f("inflow.txt"); double x;
        while (f >> x) realIn.push_back(x);
        useReal = (realIn.size() == 48);
        if (!useReal) { cout << "inflow.txt must have 48 numbers\n"; return 1; }
    }
    int N = (tier == 'M' || tier == 'm') ? 480 : 120;
    double dx = 120000.0 / N;
    const int REPS = 3;                 
    vector<double> resS, resP, r;
    double tS = 1e9, tP = 1e9, stencilS = 0, t, st, dt;
    int spH;
    string runS, runP;                  
    for (int k = 0; k < REPS; k++) {
        simulate(N, dx, false, 1, r, t, st, spH, dt);
        runS += to_string(t) + " ";
        if (t < tS) { tS = t; stencilS = st; resS = r; }
        cout << "serial run " << k + 1 << ": " << t << " s\n";
    }
    for (int k = 0; k < REPS; k++) {
        simulate(N, dx, true, threads, r, t, st, spH, dt);
        runP += to_string(t) + " ";
        if (t < tP) { tP = t; resP = r; }
        cout << "OpenMP run " << k + 1 << ": " << t << " s\n";
    }
    
    bool ok = true;
    for (size_t k = 0; k < resS.size(); k++)
        if (fabs(resS[k] - resP[k]) > 1e-9 * max(1.0, fabs(resS[k]))) ok = false;
    double updates = (double)N * N * 48 * spH;
    double f = 1.0 - stencilS / tS;      
    cout << "\nGrid " << N << "x" << N << ", dt = " << dt << " s, steps for 48 h = " << 48 * spH << "\n";
    cout << "Cell updates = " << updates << "\n";
    cout << "Serial time (min) = " << tS << " s (" << tS / updates * 1e9 << " ns per cell update)\n";
    cout << "OpenMP time (min) = " << tP << " s with " << threads << " threads\n";
    cout << "Speedup = " << tS / tP << ", Efficiency = " << tS / tP / threads << "\n";
    cout << "Serial vs OpenMP results: " << (ok ? "MATCH" : "MISMATCH") << "\n";
    cout << "Profile: stencil = " << 100 * stencilS / tS << " % of serial time; boundary + reductions + top-20 = " << 100 * f << " %\n";
    cout << "Serial fraction f = " << f << ", Amdahl limit 1/f = " << 1 / f
         << ", Amdahl speedup with " << threads << " threads = " << 1 / (f + (1 - f) / threads) << "\n";
    const double* last = &resS[47 * PER_HOUR];     
    cout << "Field total = " << resS.back() << ", cells > 150: " << last[27] << ", cells > 250: " << last[28]
         << ", top hotspot = " << last[29] << "\n";
    string tag = string(N == 480 ? "M" : "S") + (useReal ? "_real" : "_synthetic");
    saveResults(resS, N, tag);
    ofstream sum(("run_" + tag + ".txt").c_str());
    sum << "threads " << threads << "\nserial_runs " << runS << "\nopenmp_runs " << runP
        << "\nserial_min " << tS << "\nopenmp_min " << tP << "\nspeedup " << tS / tP
        << "\nefficiency " << tS / tP / threads << "\nmatch " << (ok ? "MATCH" : "MISMATCH")
        << "\nstencil_percent " << 100 * stencilS / tS << "\nrest_percent " << 100 * f
        << "\namdahl_speedup " << 1 / (f + (1 - f) / threads) << "\n";
    cout << "Saved run_" << tag << ".txt, districts_" << tag << ".csv, hotspots_" << tag << ".csv\n";
    cout << "\nPress Enter to close...";
    cin.ignore(1000, '\n'); cin.get();
    return 0;
}
