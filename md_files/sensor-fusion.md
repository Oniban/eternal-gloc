  Defining the Sensor Fusion Problem
  To implement sensor fusion effectively in this repository, we must design around two physical realities of the challenge:                     
                                                                                                                                                
  1. The prior map is purely geometric (3D point cloud with normals, no RGB textures), while the camera provides 2D RGB.                        
  2. The search space is large (161 × 98  m), the camera HFOV is only                                                                           
                                                                                                                                                
      ∘                                                                                                                                         
    90                                                                                                                                          
                                                                                                                                                
  forward, and compute is constrained to CPU only.                                                                                              
                                                                                                                                                
  Evaluating camera features globally across millions of grid cells is computationally intractable and prone to false matches. Therefore, the   
  optimal approach is a hierarchical / candidate-level late-fusion architecture: LiDAR + Gravity handles global search and generates candidate  
  poses, while the Camera + 3D normals evaluate and disambiguate those candidates.                                                              
  ──────                                                                                                                                        
  ### System Architecture Overview                                                                                                              
                                                                                                                                                
┌───────────────────────────────────────┬────────────────────────────┐
│   "Stage 0"Stagey1:iGlobalcGeometric Filtering (LiDAR)"            │
│                                       │                            │
│                                       │                            │
│ ┌───────────────────────────────────┐ │ ┌────────────────────────┐ │
│ │                                   │ │ │                        │ │
│ │    calib.json (gravity_in_base)   │ │ │ lidar.pcd (360° sweep) │ │
│ │                                              │ │ │                        │ │
│ └───────────────────────┬──────────────────────┘ │ └────────────┬───────────┘ │
  │                      │                     │              │             │
  │                      ▼                     │              │             │
  │ ┌────────────────────────────────────────┐ │              │             │
  │ │                                        │ │              │             │
  │ │   Constrain Roll=0, Pitch=0, Z=1.0m    │ │              │             │
  │ │                                        │ │              │             │
  │ │      (6-DoF → 3-DoF SE(2) Search)      │ │              │             │
  │ │                                        │ │              │             │
  │ └────────────────────┬───────────────────┘ │              │             │
  │                      │                     │              │             │
  ├──────────────────────┼─────────────────────┘              │             │
│                      │                     │                              │                                                                │
│                      ├─────────────────────┘                              │                                                                │
│                      │                                                    │                                                                │
│                      ▼                                                    │                                                                │
│ ┌────────────────────────────────────────┐                                │                                                                │
│ │                                        │                                │                                                                │
│ │      Multi-Slice FFT Correlation       │                                │                                                                │
│ │                                        │                                    │                                                         │
│ │          (Exhaustive 2D BEV)           │                                    │                                                         │
│ │                                        │                                  │ │                                          │              │
│ └────────────────────┬───────────────────┘                                  │ │                                          │              │
│                      │                                                      │ │                                          │              │
│                      ▼                                                      │ │                                          │              │
│ ┌────────────────────────────────────────┐                                  │ │                                          │              │
│ │                                        │                                  │ │                                          │              │
│ │ Extract Top-K Spatially Distinct Modes │                                  │ │                                          │              │
│ │                                        │                                  │ │                                          │              │
│ │       (K=3 to 5, min_sep ≥ 5.0m)       │                                  │ │                                          │              │
│ │                                            │                                  │ │                                          │              │
│ └──────────────────────┬─────────────────────┘                                  │ │                             ┌────────────┘              │
│                        │                                                        │ │                             │                           │
├────────────────────────┼────────────────────────────────────────────────────────┼─┘                             │                           │
│                        │                                                        │                               │                           │
│                        │                                                        │                               │                           │
│                        │                                                        │                               │                           │
│                        ▼                                                        │                               │                           │
│ ┌────────────────────────────────────────────┐                                  │                               │                           │
│ │                                            │                                  │                               │                           │
│ │        Evaluate Each Hypothesis Tk         ├───────────────────┐              │                               │                           │
│ │                                            │                   │              │                               │                           │
│ └──────────────────────┬─────────────────────┘                   │              │                               │                           │
│                        │                                         │              │                               │                           │
│                        ▼─────────────────────────────────────────▼──────────────┘                               │                           │
│ ┌────────────────────────────────────────────┐   ┌──────────────────────────────┐                               │                           │
│ │                                            │   │                              │                               │                           │
│ │           Camera Edge Agreement            │   │ 3D Point-to-Plane Residual / │                               │                           │
│ │                                            │   │                              │◄──────────────────────────────┘                           │
│ │          (Canny vs Projected Map)          │   │ Fine Ceiling Disambiguation  │                                                           │
│ │                                            │   │                              │                                                           │
│ └──────────────────────┬─────────────────────┘   └───────────────┬──────────────┘                                                           │
│                        │                                         │                                                                          │
│                        ▼                                         │                                                                          │
│ ┌────────────────────────────────────────────┐                   │                                                                          │
│ │                                            │                   │                                                                          │
│ │          Joint Confidence Fusion           │                   │                                                                          │
│ │                                            │◄──────────────────┘                                                                          │
│ │ S_total = α·S_lidar + β·S_cam + γ·S_normal │                                                                                              │
│ │                                            │                                                                                              │
│ └──────────────────────┬─────────────────────┘                                                                                              │
│                        │                                                                                                                    │
└────────────────────────┼────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
                         │
┌────────────────────────┼───────────────────────┐
│         "Stage 3: Decision & Hedging"          │
│                        ▼                       │
│ ┌────────────────────────────────────────────┐ │
│ │                                            │ │
│ │  Margin-Based Multi-Hypothesis Allocation  │ │
│ │                                            │ │
│ │       (w0, w1, w2 summing to ≤ 1.0)        │ │
│ │                                            │ │
│ └──────────────────────┬─────────────────────┘ │
│                        │                       │
│                        ▼                       │
│ ┌────────────────────────────────────────────┐ │
│ │                                            │ │
│ │               submission.txt               │ │
│ │                                            │ │
│ └────────────────────────────────────────────┘ │
│                                                │
└────────────────────────────────────────────────┘
  ──────                                                                                                                                        
  ### Layer-by-Layer Implementation                                                                                                             
                                                                                                                                                
  #### 1. Early Kinematic Fusion: Gravity-Constrained Dimensionality Reduction                                                                  
                                                                                                                                                
  In SENSORS.md:32-48, the sensor rig provides gravity_in_base: [0.0, 0.0, -9.81].                                                              
                                                                                                                                                
  • Action: Align the LiDAR coordinate system with gravity. Because the AMR is ground-level on a flat floor, this locks roll ≈ 0, pitch ≈ 0, and
  mount height z = 1.0  m.                                                                                                                      
  • Result: Converts an intractable 6-DoF global volumetric search into a 3-DoF SE(2) search (x,y,yaw).                                         
                                                                                                                                                
  #### 2. LiDAR Search: Extract Top-K Distinct Spatial Modes                                                                                    
                                                                                                                                                
  The current baseline in run.py:34-37 outputs only a single hypothesis via argmax. When an aisle alias occurs (such as scenario 000014, where a
  structurally identical bay sits 110.2  m down the aisle), argmax locks onto the wrong peak.                                                   
                                                                                                                                                
  • Action: Modify match_scan_to_map in bev.py:148-154 to collect the top-K peaks using Non-Maximum Suppression (NMS):                          
    def extract_top_k_peaks(combined_scores: np.ndarray, yaws: np.ndarray,                                                                      
                            resolution: float, k: int = 5, min_sep_m: float = 5.0):                                                             
        """Extracts up to k peaks separated by at least min_sep_m (one rack pitch)."""                                                          
        # Find local maxima across (x, y, yaw)                                                                                                  
        # Suppress coordinates within min_sep_m of an already selected peak                                                                     
        # Return candidate poses [(x, y, yaw, score), ...]                                                                                      
                                                                                                                                                
  • Use a separation threshold ≥5.0  m (the rack pitch) to ensure hypotheses represent genuinely competing aisle locations rather than sub-pixel
  duplicates.                                                                                                                                   
                                                                                                                                                
  #### 3. Cross-Modal Fusion: Camera-to-Map Edge Agreement                                                                                      
                                                                                                                                                
  The map has no RGB texture, but it has structural boundaries (rack columns, ceiling trusses, skylights). The camera captures these boundaries 
  from a forward perspective.                                                                                                                   
                                                                                                                                                
  The mechanics already exist in :                                                                                                              
                                                                                                                                                
  1. Projection with Occlusion Culling:                                                                                                         
  projection.py:30-52 transforms local map points into camera coordinates using                                                                 
                                                                                                                                                
    T        = T        ·T                                                                                                                      
     map→cam    map→base  base→camera                                                                                                           
                                                                                                                                                
  , applying pinhole projection K.                                                                                                              
  projection.py:54-72 executes a coarse z-buffer to prevent points behind rack walls from showing through.                                      
  2. Adaptive Edge Detection:                                                                                                                   
  edge_score.py:13-26 computes an auto-thresholded Canny edge map adapted to low-contrast warehouse lighting.                                   
  edge_score.py:28-43 creates edge silhouettes from the projected 3D structure.                                                                 
  3. Chamfer / Overlap Score:                                                                                                                   
  edge_score.py:45-64 calculates the symmetric overlap within a 2-pixel tolerance.                                                              
                                                                                                                                                
  Integrating directly into the solver loop:                                                                                                    
  Instead of running vision as a detached secondary script (run.py), call score_hypothesis directly inside the worker process on the K extracted
  candidates:                                                                                                                                   
                                                                                                                                                
    # Evaluate vision only for the K candidates (takes ~15-20 ms total per scenario)                                                            
    for cand in candidates:                                                                                                                     
        cand["cam_score"] = score_hypothesis(                                                                                                   
            map_points, cand["T"], T_base_camera, K, width, height, image_edges                                                                 
        )                                                                                                                                       
                                                                                                                                                
  #### 4. Fine-3D & Normal Residual Fusion                                                                                                      
                                                                                                                                                
  As noted in breakthroughs.md:68-86, prior_map.pcd contains baked-in surface normals (normal_x, normal_y, normal_z) that 2D BEV projection     
  discards:                                                                                                                                     
                                                                                                                                                
  • Crop the map around each candidate (r = 10  m).                                                                                             
  • Compute point-to-plane residual using the baked-in normals:                                                                                 
                                                                                                                                                
    rᵢ = (R·pᵢ + t - qᵢ)·nᵢ                                                                                                                     
                                                                                                                                                
  • A false alias bay might have similar 2D occupancy, but ceiling HVAC/conduit fixtures and vertical upright alignment will produce higher 3D  
  normal residuals.                                                                                                                             
                                                                                                                                                
  #### 5. Confidence Calibration & Multi-Hypothesis Hedging                                                                                     
                                                                                                                                                
  The competition loss function charges a penalty for incorrect guesses as well as unallocated weight:                                          
                                                                                                                                                
        M-1                                                                                                                                     
    L =  ∑  wₖ·L(Tₖ) + (1 - ∑wₖ)·1.0                                                                                                            
        k=0                                                                                                                                     
                                                                                                                                                
  Combine normalized multi-modal scores:                                                                                                        
                                                                                                                                                
    Sₖ = w     ·S        + w   ·S      + w      ·S                                                                                              
          lidar  lidar,k    cam  cam,k    normal  normal,k                                                                                      
                                                                                                                                                
  • Clear Winner (Margin >15%):                                                                                                                 
  Assign w₀ = 1.0 to the top hypothesis. Avoid splitting weight on unambiguous scenarios.                                                       
  • Competing Aliases (Margin <10%, e.g., Top 2 candidates):                                                                                    
  Distribute weight (e.g., w₀ = 0.60,w₁ = 0.40).                                                                                                
  │ Impact on Scenario 000014: A 0.60/0.40 hedge across the two bays bounds the worst-case loss from 0.70 → 0.28, instantly boosting the overall
  │ challenge score by +0.9  points even if vision has partial confidence.                                                                      
  
  ──────
  ### Track B: Odometry + IMU + Multi-Sweep Fusion
  
  If working on Track B (documented in SENSORS.md:50-53 and CHALLENGE.md):
  
  1. ES-EKF / Factor Graph Pre-Integration:
  Fuse high-rate (200 Hz) imu.csv (
  
    a ,a ,a ,g ,g ,g
     x  y  z  x  y  z
  
  ) with noisy wheel odometry.txt to estimate reliable inter-frame transformations
  
    ΔT
      t,t+1
  
  .
  2. Multi-Sweep Submap Accumulation:
  Instead of matching a single scan, accumulate 3  to  5 consecutive LiDAR sweeps into a local multi-view submap.
  3. Aisle Ambiguity Resolution:
  Driving along an aisle accumulates longitudinal constraints that break the single-bay translational symmetry before running global            
  registration.
  ──────
  ### Step-by-Step Implementation Roadmap
  
  1. Unify the Pipeline:
  Import projection.py and edge_score.py into your primary solver (e.g., in src/ or an updated run.py).
  2. Add Top-K NMS to Correlation:
  Update the FFT correlative search to retain the top-3 spatially separated candidate poses (x,y,θ).
  3. Add Camera Verification:
  Load camera.png once per scenario, compute image_edge_map(image), and score each of the 3 candidates with score_hypothesis(...).              
  4. Calibrate Fusion Weights & Hedging:
  Benchmark on the 40 dev scenarios using eval/score.py to tune the margin threshold for multi-hypothesis weight splitting.

