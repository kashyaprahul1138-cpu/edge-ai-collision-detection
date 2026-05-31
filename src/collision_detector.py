#!/usr/bin/env python3
"""
Collision Detection & Time-to-Collision (TTC) Evaluator

Fuses simulated object bounding boxes with camera projection geometries 
to calculate real-time distance, relative velocity, and collision risk.

Author: Rahul Kashyap S B
Date: 2026-05-31
"""

import time
from typing import Dict, Tuple, List, Optional

class CollisionDetector:
    def __init__(self, focal_length_px: float = 650.0):
        # Camera focal length calibrated in pixels
        self.focal_length = focal_length_px
        
        # Standard average heights of classes in meters
        self.class_heights: Dict[str, float] = {
            "car": 1.5,
            "pedestrian": 1.7,
            "bicycle": 1.4,
            "motorcycle": 1.5
        }
        
        # Tracking database to store historic target telemetry
        # Format: { track_id: (timestamp, distance_m) }
        self.history: Dict[int, Tuple[float, float]] = {}

    def estimate_distance(self, bbox_height_px: float, class_label: str) -> float:
        """
        Estimates the distance to an object using the pinhole camera geometry.
        Formula: d = (f * H) / h
        """
        real_height = self.class_heights.get(class_label.lower(), 1.5)
        if bbox_height_px <= 0:
            return float('inf')
        
        distance = (self.focal_length * real_height) / bbox_height_px
        return distance

    def process_target(self, track_id: int, class_label: str, bbox: Tuple[int, int, int, int], 
                       current_time: float) -> Tuple[float, float, Optional[float]]:
        """
        Processes a single tracked target to calculate distance, velocity, and TTC.
        BBox format: (xmin, ymin, xmax, ymax)
        
        Returns:
            Tuple: (distance_m, relative_velocity_m_s, time_to_collision_s)
        """
        ymin, ymax = bbox[1], bbox[3]
        height_px = float(ymax - ymin)
        
        # 1. Estimate distance
        distance = self.estimate_distance(height_px, class_label)
        
        # Initialize calculations
        velocity = 0.0
        ttc = None
        
        # 2. Check history to calculate relative velocity
        if track_id in self.history:
            prev_time, prev_dist = self.history[track_id]
            dt = current_time - prev_time
            
            if dt > 0:
                # Relative closing velocity (positive means gap is shrinking)
                velocity = (prev_dist - distance) / dt
                
                # 3. Calculate Time-to-Collision (TTC = d / v_rel)
                if velocity > 0.1:  # Only evaluate if closing the distance gap
                    ttc = distance / velocity
        
        # 4. Save state to history
        self.history[track_id] = (current_time, distance)
        
        return distance, velocity, ttc

    def evaluate_risk_level(self, distance: float, ttc: Optional[float]) -> str:
        """
        Classifies risk based on safety thresholds.
        """
        if ttc is None:
            return "SAFE"
        
        if ttc <= 1.2:
            return "CRITICAL ALERT (AEB INITIATED)"
        elif ttc <= 2.2:
            return "WARNING (DRIVER HUD ALERT)"
        else:
            return "MONITORING"


# ==========================================
# Run Simulation Test Scenario
# ==========================================
def main():
    print("=========================================================")
    print("      Edge AI Forward Collision Warning (FCW) Engine     ")
    print("=========================================================")

    detector = CollisionDetector(focal_length_px=700.0)
    
    # Simulation representing a vehicle directly ahead deceleration cycle
    # We simulate receiving bounding box telemetry for a tracked 'car' (ID: 42)
    # The car starts far away (box is small) and gets closer (box grows)
    
    # Simulated camera stream at 10 FPS (dt = 0.1s)
    simulated_frames = [
        # (frame_idx, class, xmin, ymin, xmax, ymax)
        (1, "car", 100, 200, 250, 310),  # Height: 110px
        (2, "car", 98,  195, 252, 315),  # Height: 120px
        (3, "car", 95,  188, 255, 325),  # Height: 137px
        (4, "car", 90,  175, 260, 340),  # Height: 165px
        (5, "car", 82,  155, 270, 365),  # Height: 210px
        (6, "car", 70,  120, 285, 400),  # Height: 280px
        (7, "car", 50,  70,  310, 450),  # Height: 380px
    ]
    
    track_id = 42
    start_time = time.time()
    dt = 0.10  # 100ms interval
    
    for i, frame in enumerate(simulated_frames):
        _, label, xmin, ymin, xmax, ymax = frame
        current_sim_time = start_time + (i * dt)
        bbox = (xmin, ymin, xmax, ymax)
        
        # Calculate kinematics
        dist, vel, ttc = detector.process_target(track_id, label, bbox, current_sim_time)
        risk = detector.evaluate_risk_level(dist, ttc)
        
        print(f"\n[Frame {i+1}] Processing Track ID {track_id} ({label.upper()})")
        print(f"Bounding Box : H: {ymax - ymin}px | Coordinates: ({xmin}, {ymin}, {xmax}, {ymax})")
        print(f"Calculations : Est. Distance: {dist:.2f}m | Rel. Velocity: {vel:.2f}m/s")
        
        if ttc is not None:
            print(f"Prediction   : Time-To-Collision (TTC): {ttc:.2f} seconds")
        else:
            print("Prediction   : TTC: N/A (Stabilizing history)")
            
        print(f"System State : RISK LEVEL: {risk}")
        time.sleep(0.05)

    print("\n=========================================================")
    print("      Simulation Complete. All risk logic executed.      ")
    print("=========================================================")

if __name__ == "__main__":
    main()
