# PST-ODE: Multi-vehicle multi-modal trajectory prediction on highways using physics-guided spatio-temporal neural ordinary differential equations

## Overview

**P**hysics-guided **S**patio-**T**emporal neural **O**rdinary **D**ifferential **E**quations (PST-ODE) is designed to improve the accuracy, robustness, and physical consistency of multi-vehicle multi-modal trajectory prediction in highway environments. Highways involve complex interactions such as lane changes, merges, and high-speed maneuvers, where traditional discrete sequence models often suffer from unstable long-horizon predictions. PST-ODE addresses these challenges using a physics-guided continuous-time modeling approach, producing smooth, reliable, and multi-modal trajectory forecasts suitable for intelligent driving applications.

---

## Prediction Demo

Below are visual demonstrations of PST-ODE on different driving behaviors and datasets.

### **➡️ Straight Driving (highD Dataset)**

Trajectory prediction for vehicles maintaining high-speed lane-keeping behavior.  
![Straight Driving - highD](assets/highd-lk.gif)

Ground Truth Trajectory: Red | Best Prediction Trajectory: Blue

---

### **➡️ Lane Change / Merge Scenarios (highD Dataset)**

Prediction under lane changes and interactions with surrounding vehicles.

![Lane Change - highD](assets/highd-lc.gif)

Ground Truth Trajectory: Red | Best Prediction Trajectory: Blue

---

### **➡️ On / Off Ramp Scenarios (exiD Dataset)**

Complex merge/diverge interactions on highway ramps.

![Ramp Scenario - exiD](assets/exid-0.gif)

![Ramp Scenario - exiD](assets/exid-1.gif)

![Ramp Scenario - exiD](assets/exid-2.gif)

Ground Truth Trajectory: Red | Best Prediction Trajectory: Blue

---

### **➡️ Multi-vehicle Multi-modal Predictions**

PST-ODE generates multiple plausible future trajectories for each vehicle, capturing uncertainty in driver behavior. (Modal Number = 6)

![Multi-modal Predictions](assets/highd-m0.gif)

![Multi-modal Predictions](assets/highd-m1.gif)

![Multi-modal Predictions](assets/exid-m0.gif)

![Multi-modal Predictions](assets/exid-m1.gif)

---

## Dataset

### 📘 highD Dataset

The highD dataset is a large-scale highway trajectory dataset recorded using drones above German highways. It provides high-resolution, unobstructed, and lane-accurate vehicle trajectories suitable for modeling high-speed traffic behavior.

Key characteristics:

- website: [highD Dataset](https://www.levelxdata.com/highd-dataset/)

- Environment: Straight multi-lane highway segments

- Sampling rate: 25 Hz

- Annotations: 2D position, velocity, acceleration, vehicle class ...

- Scale: 110,000+ vehicles, 147+ hours of recordings, 44,500 driven kilometers and 60 recordings

- Typical scenarios: Car-following, overtaking, high-speed lane changes

highD is widely used for developing and benchmarking trajectory prediction models in structured, high-speed driving environments.

### 📘 exiD Dataset

The exiD dataset extends aerial trajectory recording to highway ramps and weaving zones, offering more complex and interactive scenarios compared with highD.

Key characteristics:

- website: [exiD Dataset](https://www.levelxdata.com/exid-dataset/)

- Environment: Ramp merges, diverges, and weaving sections

- Sampling rate: 25 Hz

- Annotations: 2D position, velocity, acceleration, heading, road topology ...

- Scale: 69,430 road users, 27,300+ driven kilometers and 93 recordings

- Typical scenarios: free flow, traffic jam, slow traffic, on/off ramp and merging

exiD captures nonlinear, intention-driven interactions, making it well suited for evaluating multi-modal and behavior-aware trajectory prediction models.

---

### Data Preparation

The files provided in the `data/` directory are only example data for demonstration and quick testing. To construct the complete datasets used in this project, please download the original highD and exiD datasets from their official websites and preprocess them using [dronalize](https://github.com/westny/dronalize).

## Citation

(Will be provided after paper acceptance.)
