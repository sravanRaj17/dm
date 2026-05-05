// You are using GCC
#include <stdio.h>
#include <limits.h>

#define MAXN 10                  // Maximum number of cities
#define INF 1000000000          // A large value to represent infinity

int n;                          // Number of cities
int cost[MAXN][MAXN];           // Cost matrix (distance between cities)
int dp[1 << MAXN][MAXN];        // DP table: dp[mask][u]
int parent[1 << MAXN][MAXN];    // To reconstruct path

int main() {
    // Read number of cities
    scanf("%d", &n);

    // Read cost matrix
    for(int i = 0; i < n; i++) {
        for(int j = 0; j < n; j++) {
            scanf("%d", &cost[i][j]);

            // No self-loop allowed → set diagonal as INF
            if(i == j) cost[i][j] = INF;
        }
    }

    // Total number of subsets (2^n)
    int FULL = (1 << n);

    // 🔹 Initialize DP table with INF
    for(int i = 0; i < FULL; i++) {
        for(int j = 0; j < n; j++) {
            dp[i][j] = INF;
        }
    }

    // 🔹 Starting condition:
    // Only city 0 is visited → mask = 000...001
    // Cost = 0 (starting point)
    dp[1][0] = 0;

    // 🔹 Main DP + Bitmask loop
    for(int mask = 0; mask < FULL; mask++) {

        // Try all current cities u
        for(int u = 0; u < n; u++) {

            // If city u is not in mask, skip
            if(!(mask & (1 << u))) continue;

            // Try to go to next city v
            for(int v = 0; v < n; v++) {

                // If city v is already visited, skip
                if(mask & (1 << v)) continue;

                // Create new mask including city v
                int newMask = mask | (1 << v);

                // Calculate new cost (u → v)
                int newCost = dp[mask][u] + cost[u][v];

                // Update DP if better cost found
                if(newCost < dp[newMask][v]) {
                    dp[newMask][v] = newCost;

                    // Store parent for path reconstruction
                    parent[newMask][v] = u;
                }
            }
        }
    }

    // 🔹 All cities visited → final mask
    int finalMask = FULL - 1;

    int minCost = INF;
    int last = -1;

    // Try ending at each city and return to 0
    for(int i = 1; i < n; i++) {

        // Total cost = DP cost + return to start
        int c = dp[finalMask][i] + cost[i][0];

        // Find minimum
        if(c < minCost) {
            minCost = c;
            last = i;
        }
    }

    // 🔹 Reconstruct path using parent array
    int path[MAXN + 1];
    int mask = finalMask;
    int idx = n;

    // End at starting city (cycle)
    path[idx--] = 0;

    // Backtrack until reaching start
    while(last != 0) {
        path[idx--] = last;

        // Get previous city
        int temp = parent[mask][last];

        // Remove current city from mask
        mask ^= (1 << last);

        last = temp;
    }

    // Start city
    path[idx] = 0;

    // 🔹 Output results
    printf("Minimum Cost is: %d\n", minCost);

    printf("Optimal Path: ");
    for(int i = idx; i <= n; i++) {
        printf("%d", path[i]);

        // Print arrow except last
        if(i < n) printf(" -> ");
    }

    return 0;
}  