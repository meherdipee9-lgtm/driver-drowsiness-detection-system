import os
import cv2
import numpy as np
import random

def create_eye_image(state="open", img_size=24, noise_level=15):
    """
    Generates a synthetic 24x24 grayscale eye image.
    - state: "open" or "closed"
    - img_size: dimension of the image (square)
    - noise_level: amount of random Gaussian noise to add
    """
    # Initialize a medium-gray background (simulating skin)
    bg_color = random.randint(140, 180)
    img = np.full((img_size, img_size), bg_color, dtype=np.uint8)
    
    center_x = img_size // 2 + random.randint(-1, 1)
    center_y = img_size // 2 + random.randint(-1, 1)
    
    if state == "open":
        # Draw the eye white (sclera) - an ellipse
        axes_x = random.randint(7, 9)
        axes_y = random.randint(4, 5)
        cv2.ellipse(img, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 230, -1)
        
        # Draw pupil/iris - a dark circle in the middle
        pupil_radius = random.randint(3, 4)
        pupil_offset_x = random.randint(-1, 1)
        pupil_offset_y = random.randint(-1, 1)
        cv2.circle(img, (center_x + pupil_offset_x, center_y + pupil_offset_y), pupil_radius, 40, -1)
        
        # Draw pupil reflection - small white dot
        cv2.circle(img, (center_x + pupil_offset_x - 1, center_y + pupil_offset_y - 1), 1, 255, -1)
        
        # Draw upper and lower eyelids (thin lines)
        cv2.ellipse(img, (center_x, center_y), (axes_x, axes_y), 0, 0, 360, 80, 1)
        
    else:  # closed eye
        # Draw a horizontal or slightly curved closed eyelid line
        start_x = center_x - random.randint(7, 9)
        end_x = center_x + random.randint(7, 9)
        
        # Slightly curved downward line for closed eyes
        pts = []
        for x in range(start_x, end_x + 1):
            # parabolic path: y = center_y + a*(x-center_x)^2
            offset_y = int(0.08 * (x - center_x) ** 2)
            pts.append([x, center_y + offset_y])
            
        pts = np.array(pts, dtype=np.int32)
        cv2.polylines(img, [pts], False, 60, thickness=2)
        
        # Draw eyelashes (small vertical-ish ticks along the curve)
        for i in range(0, len(pts), 3):
            x_pos, y_pos = pts[i]
            tick_len = random.randint(2, 4)
            cv2.line(img, (x_pos, y_pos), (x_pos, y_pos + tick_len), 40, 1)

    # Apply Gaussian blur to make the features look organic
    blur_kernel = random.choice([3, 5])
    img = cv2.GaussianBlur(img, (blur_kernel, blur_kernel), 0)
    
    # Add random pixel noise (Gaussian noise)
    noise = np.random.normal(0, random.uniform(2, noise_level), img.shape).astype(np.float32)
    img_float = img.astype(np.float32) + noise
    img = np.clip(img_float, 0, 255).astype(np.uint8)
    
    return img

def build_dataset(base_dir="dataset", num_train=300, num_test=100):
    """
    Generates and saves the synthetic dataset to disk.
    """
    categories = ["open", "closed"]
    splits = {
        "train": num_train,
        "test": num_test
    }
    
    print("Generating synthetic eye dataset...")
    
    for split, count in splits.items():
        for category in categories:
            dir_path = os.path.join(base_dir, split, category)
            os.makedirs(dir_path, exist_ok=True)
            
            print(f"Generating {count} '{category}' images for {split} set...")
            for i in range(count):
                img = create_eye_image(state=category, img_size=24)
                file_name = f"{category}_{i:04d}.png"
                full_path = os.path.join(dir_path, file_name)
                cv2.imwrite(full_path, img)
                
    print(f"Dataset generation complete. Saved in folder: {os.path.abspath(base_dir)}")

if __name__ == "__main__":
    # Generate dataset with default counts
    build_dataset()
