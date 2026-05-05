#include <stdio.h>
#include <limits.h>


int main() {
    int n;

    // Read number of dimensions
    scanf("%d", &n);

    // Array to store dimensions
    // If there are n values, then number of matrices = n-1
    int p[n];

    for(int i = 0; i < n; i++) {
        scanf("%d", &p[i]);
    }

    // DP table
    // dp[i][j] = minimum cost of multiplying matrices from i to j
    int dp[n][n];

    // 🔹 Base Case:
    // Cost of multiplying one matrix is 0
    for(int i = 1; i < n; i++) {
        dp[i][i] = 0;
    }

    // 🔹 len = length of matrix chain
    // Starts from 2 because single matrix already handled
    for(int len = 2; len < n; len++) {

        // i = starting index of matrix chain
        for(int i = 1; i < n - len + 1; i++) {

            // j = ending index of matrix chain
            int j = i + len - 1;

            // Initialize with large value (we want minimum)
            dp[i][j] = INT_MAX;

            // 🔹 Try all possible places to split (partition)
            for(int k = i; k < j; k++) {

                // Cost = left part + right part + multiplication cost
                int cost = dp[i][k]               // cost of A[i] to A[k]
                         + dp[k+1][j]            // cost of A[k+1] to A[j]
                         + p[i-1] * p[k] * p[j]; // cost of multiplying result

                // Update minimum cost
                if(cost < dp[i][j]) {
                    dp[i][j] = cost;
                }
            }
        }
    }

    // Final answer: minimum cost to multiply full chain
    printf("%d", dp[1][n-1]);

    return 0;
}