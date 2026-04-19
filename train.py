import sys
import os

sys.path.insert(0, os.path.abspath('ultralytics'))

from ultralytics import YOLO
import torch

def main():
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

  
    print("\n--- Training Baseline YOLOv8n (From Scratch) ---")
    baseline_model = YOLO("yolov8n.yaml") 
    baseline_model.train(
        data="cadi_data.yaml", 
        epochs=20,             
        imgsz=416,             
        batch=16,              
        device=0,              
        project="cadi_assignment",
        name="baseline_yolov8n"
    )

   
    print("\n--- Training Custom SimAM YOLOv8n ---")
    custom_model = YOLO("yolov8n-simam.yaml")
    custom_model.train(
        data="cadi_data.yaml", 
        epochs=20, 
        imgsz=416, 
        batch=16, 
        device=0, 
        project="cadi_assignment",
        name="custom_yolov8n_simam"
    )

if __name__ == '__main__':
    main()