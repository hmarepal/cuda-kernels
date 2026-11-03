#include <iostream>
#include <chrono>
using namespace std;

int main(){
    cout << "Hello, World!" << endl;
    int N = 100'000'000; 

    // 1 million floats initialized - garbage memory
    float* a = new float[N];
    float* b = new float[N];
    float* c = new float[N];

    // initialize values of each index of the million floats
    for(auto i = 0; i<N;i++){
        a[i] = 1.0f;
        b[i] = 2.0f;
    }
    // c[i] = a[i] + b[i] = ((c[i] = 1.0f + 2.0f) = 3)
    int count = 0;
    // time ONLY the add loop (same work the GPU kernel does)
    auto start = chrono::high_resolution_clock::now();
    for(auto i = 0; i<N;i++){
        c[i] = a[i] + b[i];
    }
    auto end = chrono::high_resolution_clock::now();
    cout << "N = " << N << ", CPU add time: "
         << chrono::duration<double, milli>(end - start).count() << " ms" << endl;
    //checks if c[i] is not 3.0f, which it will always be 
    for(auto i = 0; i<N;i++){
        if(c[i]!=3.0f){
            count++;
        }
    }

    if(count==0){
        cout << "Match" << endl;
    }

    delete[] a;
    delete[] b;
    delete[] c;

}

