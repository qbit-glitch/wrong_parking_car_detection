# Project Overview

Urban traffic management and parking enforcement have become increasingly challenging due to the rising number of vehicles in cities. Wrongly parked vehicles not only cause traffic congestion but also pose safety hazards and inconvenience to other road users. Traditional methods for detecting parking violations, such as manual monitoring by traffic officers or static sensor-based systems, are often inefficient, labor-intensive, and limited in coverage.

Recent advances in deep learning and computer vision have shown promise in automating visual detection tasks. However, current approaches for detecting wrong parking vehicles face several challenges: variability in vehicle types, diverse parking environments, occlusions, lighting conditions, and limited availability of labeled datasets. Additionally, integrating real-time detection with actionable alerts in a scalable manner remains a significant challenge.

This research aims to address these issues by developing a modern deep learning-based framework for accurate and real-time detection of wrongly parked vehicles. The proposed approach leverages state-of-the-art convolutional neural networks (CNNs) and object detection architectures, potentially augmented with attention mechanisms and temporal analysis, to improve detection accuracy under complex urban scenarios.

The core problem can be summarized as:
"How can modern deep learning techniques be effectively employed to detect wrongly parked vehicles in diverse urban environments, ensuring high accuracy, robustness, and real-time applicability?"



## **Step-by-Step Roadmap**


### **Phase 1: Dataset Collection & Preprocessing**

1. **Identify and gather relevant datasets**, for example:

   * **PKLot Dataset** (parking lot images under various weather conditions).
   * **CNRPark-EXT Dataset** (images of cars in parking lots with labels for occupancy).
   * **Open Images Dataset / COCO** (for general vehicle detection, if needed).

2. **Data cleaning and preprocessing**:

   * Resize images to a consistent size suitable for your model.
   * Normalize images (scaling pixel values to [0,1]).
   * Data augmentation to improve model robustness (rotation, brightness, flips, etc.).

3. **Split dataset** into training, validation, and testing sets.

---

### **Phase 2: Model Selection & Development**

1. **Select a base deep learning model**:

   * Object detection: YOLOv8, Faster R-CNN, RetinaNet, EfficientDet. Use all four to have detailed comparison.
   * Include attention mechanisms for better feature extraction.

2. **Adapt the model** to the specific task:

   * If dataset has occupancy labels, classify each parking slot as occupied or wrongly parked.
   * If dataset has bounding boxes for vehicles, detect and analyze positioning for wrong parking.

3. **Implement the model using a deep learning framework**:

   * Use PyTorch .
   * Use transfer learning with pretrained weights (on COCO/Open Images) for faster convergence.

---

### **Phase 3: Model Training & Optimization**

1. **Define loss functions** appropriate for detection (e.g., IoU loss, cross-entropy).

2. **Train the model**:
   * Experiment with batch size, learning rate, and optimizer selection.
   * Use early stopping to avoid overfitting.
3. **Monitor metrics**:

   * Detection accuracy (mAP – mean Average Precision).
   * Precision, recall, F1-score.
   * Real-time inference speed (FPS).

---

### **Phase 4: Evaluation & Benchmarking**

1. **Evaluate the trained model** on the testing set.
2. **Compare with baseline methods** (existing approaches in literature).
3. **Analyze performance under challenging scenarios**:

   * Occlusion, different lighting, crowded parking.
4. **Perform ablation studies** if applicable:

   * E.g., effect of data augmentation, attention mechanism, or model architecture.

---

### **Phase 5: Integration & Visualization**

1. **Develop a real-time inference module**:

   * Input: Video feed or camera stream.
   * Output: Bounding boxes and labels for wrongly parked vehicles.
2. **Visualize results**:

   * Overlay detected vehicles on images/video.
   * Highlight wrong parking instances.
