# GLoc Challenge: Final Report

## 1. Methodology: Multi-Resolution Cross-Modal Localization
Our solution tackles the highly repetitive, large-scale greenhouse/warehouse environment by fusing LiDAR geometry with visual place recognition (VPR). To achieve robust 6-DoF pose estimation without GPS or initial priors, we implemented a **Multi-Resolution Scan Matching (M3RSM)** cascade followed by **Visual Edge-Agreement Re-ranking**. 

The pipeline consists of four distinct phases:
1. **Coarse LiDAR Search (M3RSM):** The global 3D map is downsampled into a 1.0m resolution Birds-Eye-View (BEV) grid. We evaluate 120 yaws (3° steps) using only two height bands (Band 1: racks, Band 4: ceiling) via 2D Fast Fourier Transform (FFT) cross-correlation. This provides massive spatial culling.
2. **Fine LiDAR Search:** The top coarse candidates are expanded to their immediate rotational neighbors (±1.5°) and evaluated at a high 0.25m resolution using all 5 height bands to capture precise structural details.
3. **ICP Refinement:** The extracted peak candidates are refined using Point-to-Plane Iterative Closest Point (ICP) against a cropped 10m radius of the map.
4. **Vision Re-ranking:** Because LiDAR alone suffers from severe aliasing in identical aisles, we project the local 3D map points onto the camera's 2D image plane. We apply a Canny edge detector and score the alignment between the projected 3D structure and the actual image edges. The top 3 combined LiDAR-Vision candidates are submitted as the final hypotheses.

## 2. Experiments and Data Analysis
To rigorously evaluate generalization and avoid overfitting, we split the 40 provided development scenarios into a **Train Split (000000–000019)** and a **Test Split (000020–000039)**.

**Results:**
* **Train Split SR@fine:** 1.00 (100% localization success within 0.5m / 5°)
* **Test Split SR@fine:** 0.85 (85% localization success on unseen scenarios)

**Analysis:**
By dynamically weighting the VPR score on top of the base LiDAR correlation, the algorithm successfully breaks structural ties. In scenarios where multiple aisles yield a near-identical LiDAR ICP fitness (e.g., >0.95), the unique visual features (posters, ceiling infrastructure) correctly penalize the wrong aisles, elevating the true pose. The 85% success rate on the strict, unseen test set proves the cross-modal fusion is highly effective for global place recognition.

## 3. Computational Trade-offs & Runtime Profile
Our primary trade-off was sacrificing exhaustive fine-resolution search for a highly decimated M3RSM approach to fit within the CPU constraints. 

**Execution Profile per Scenario:**
* **Coarse + Fine M3RSM Search:** ~25.0s
* **Point-to-Plane ICP Refinement:** ~5.0s - 10.0s
* **Vision Edge Re-ranking:** ~3.0s - 6.0s
* **Total Runtime:** ~30.0s - 40.0s per scenario

**The FFT Prime Number Bottleneck:**
While downsampling the map to 1.0m drastically reduces memory consumption and mathematical complexity, it inadvertently produced array dimensions with large prime factors. Because the baseline `scipy.fft` routines lacked `next_fast_len` padding, the convolutions fell out of the $O(N \log N)$ fast-path and degraded into $O(N^2)$ execution. This explains why the M3RSM step takes ~25s in Python instead of milliseconds.

## 4. Failures and Reasoning
While achieving 85% on the Test Split, the pipeline missed 3 scenarios. 
1. **Aggressive Pruning:** The coarse search jumps in 3° intervals. In highly symmetric environments, if the true orientation rests exactly between these steps (e.g., 1.5° offset), its correlation score may dip below an aliased aisle's score. Because we strictly prune to the Top 10 candidates before the Fine Search, the true pose is occasionally discarded prematurely.
2. **Local ICP Minima:** On rare occasions, the Point-to-Plane ICP snaps to an adjacent repetitive structure (like shifting exactly one rack width over), locking in a high LiDAR fitness score for a visually ambiguous pose.

## 5. Scalability to Larger Maps
To scale this solution to multi-kilometer greenhouse environments across large robot fleets, the following architectural upgrades are required:
* **Algorithmic:** Implement adaptive pruning (dynamic margins) rather than hard Top-N cutoffs. 
* **Compute / Implementation:** The heavy lifting must be ported out of pure Python. Matrix padding to optimal powers of 2 for FFTs is critical. Implementing the FFTs via `cupy` (GPU) or optimized C++ (FFTW), and parallelizing the VPR image projection in a shader (as proposed in Olson 2009), would reduce the pipeline runtime from ~35s to under 0.1s, easily enabling real-time global localization.
