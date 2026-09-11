## **Overview**

The generate\_scenario.py script is a batch-generation tool designed to create synthetic, sensor-compliant local LiDAR scenarios from a global 3D point cloud map. It mathematically slices local views from the provided map, simulates physical sensor constraints (such as occlusion, field-of-view, and range), and outputs the resulting data into a strict directory structure required for evaluation.

For each scenario, the script automatically generates the local point cloud, constructs the necessary configuration files, and appends the ground-truth coordinates into a centralized grading key.

&nbsp;

## **Generated Output Structure**

When executed, the script builds a specific folder hierarchy for each scenario ID:

* **lidar.pcd**: The synthetic local 3D point cloud, transformed into the robot's unaligned local sensor frame.  
* **meta.json**: Contains the specific scenario ID, track information, and world ID.  
* **calib.json**: Contains the extrinsic and intrinsic calibration parameters for the sensor rig.  
* **camera\_info.json**: Contains the camera distortion and projection matrices.  
* **gt/A.txt**: A central text file where the 3x4 ground-truth matrix for every generated scenario is appended in scientific notation.

&nbsp;

## **Modifiable Parameters**

You can customize the generation behavior by modifying specific parameters within the script.

### **1\. Main Execution Parameters(found at eof)**

These parameters are located at the very bottom of the script inside the if \_\_name\_\_ \== "\_\_main\_\_": block. They control the batch generation process:

* **map\_path**: The file path to the input global point cloud map (default is set to "map/prior\_map.pcd").  
* **base\_dir**: The root directory where the output scenarios and ground-truth folder will be saved (default is set to "scenarios/dev").  
* **num\_scenarios**: The total number of scenarios to generate in one batch (default is set to 600).  
* **start\_index**: The numerical ID to begin naming the folders from, allowing sequential generation across multiple runs (default is set to 190).

&nbsp;

### **2\. Spatial Bounding Parameters**

These parameters define the physical boundaries within the global map where the robot can randomly spawn. They are located inside the batch\_generate\_scenarios function:

* **rand\_x**: The minimum and maximum X-coordinate bounds for the random spawn location (default is 0.3 to 161.0).  
* **rand\_y**: The minimum and maximum Y-coordinate bounds for the random spawn location (default is 0.3 to 97.8).  
* **rand\_yaw**: The rotational bounds for the robot's facing direction (default is a full 360-degree spread from 0.0 to 2 \* np.pi).

&nbsp;

### **3\. Sensor Specification Parameters**

If you need to change the physical properties of the simulated LiDAR, these internal variables are located inside the generate\_single\_scan function:

* **pose\_z**: The physical height of the sensor above the floor (locked to 1.0 meters).  
* **Operating Range**: The minimum and maximum depth distances the sensor can detect (filtered to keep points between 0.5 and 70.0 meters).  
* **Vertical Field of View (FOV)**: The elevation limits of the LiDAR beams (filtered between \-15.0 and 45.0 degrees).  
* **Ray-Binning Resolution**: The structural grid of the sensor, consisting of 31 beam steps (32 total beams) and 1800 horizontal angular samples.  
* **Range Noise**: The amount of Gaussian error injected into the final depth ray measurements (default standard deviation is 0.02 meters).

&nbsp;

Also, you have to run it in docker.

&nbsp;

&nbsp;

```shell
docker run -it -v ${PWD}:/workspace -w /workspace eternal-gloc-runtime /bin/bash
```

&nbsp;

replace **eternal-gloc-runtime** with the name of your image.

&nbsp;

Then

&nbsp;

&nbsp;

```shell
python3 generate_scenario.py
```

&nbsp;