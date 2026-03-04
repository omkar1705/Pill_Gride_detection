import ultralytics
ultralytics.checks()
from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict

# Load a model
modelp = YOLO("runs/detect/train/weights/best.pt")  # load a fine-tuned model

# Inference using the model (without boxes and labels)
# Use a confidence threshold to avoid false positives in empty blister slots
prediction_results = modelp.predict("pill2.jpg", save=False, show_labels=False, show_boxes=False, conf=0.4)

def cluster_points(points, threshold):
    """Cluster points that are close together using simple distance-based clustering"""
    if len(points) == 0:
        return []
    
    points = np.array(points)
    sorted_indices = np.argsort(points)
    sorted_points = points[sorted_indices]
    
    clusters = np.zeros(len(points), dtype=int)
    cluster_id = 0
    current_cluster_points = [sorted_points[0]]
    clusters[sorted_indices[0]] = cluster_id
    
    for i in range(1, len(sorted_points)):
        # Check if this point is close to the current cluster
        if sorted_points[i] - current_cluster_points[-1] <= threshold:
            # Add to current cluster
            clusters[sorted_indices[i]] = cluster_id
            current_cluster_points.append(sorted_points[i])
        else:
            # Start a new cluster
            cluster_id += 1
            clusters[sorted_indices[i]] = cluster_id
            current_cluster_points = [sorted_points[i]]
    
    return clusters.tolist()

def create_grid(centers, img_shape, boxes_xy):
    """Create grid based on pill centers"""
    if len(centers) == 0:
        return [], [], [], None
    
    centers_np = np.array(centers)
    x_coords = centers_np[:, 0]
    y_coords = centers_np[:, 1]
    
    # Cluster into rows and columns
    # Estimate threshold as 20% of the average spacing
    x_sorted = np.sort(x_coords)
    y_sorted = np.sort(y_coords)
    
    if len(x_sorted) > 1:
        x_threshold = np.mean(np.diff(x_sorted)) * 0.3
        y_threshold = np.mean(np.diff(y_sorted)) * 0.3
    else:
        x_threshold = 50
        y_threshold = 50
    
    # Cluster x and y coordinates
    x_clusters = cluster_points(x_coords, x_threshold)
    y_clusters = cluster_points(y_coords, y_threshold)
    
    # Group pills by row and column
    pill_grid = defaultdict(dict)  # {row_id: {col_id: (x, y)}}
    
    for i, (x, y) in enumerate(centers):
        row_id = y_clusters[i]
        col_id = x_clusters[i]
        pill_grid[row_id][col_id] = (x, y)
    
    # Get unique row and column IDs and sort them
    row_ids = sorted(pill_grid.keys())
    col_ids = sorted(set(col_id for row in pill_grid.values() for col_id in row.keys()))
    
    # Organize pills into a 2D grid
    grid = []
    for row_id in row_ids:
        row = []
        for col_id in col_ids:
            if col_id in pill_grid[row_id]:
                row.append(pill_grid[row_id][col_id])
            else:
                row.append(None)
        grid.append(row)
    
    # Find bottom-right pill (Priority: Bottom Row -> Rightmost Column)
    bottom_right_cell = None
    if len(grid) > 0:
        # Iterate rows from bottom to top to find the last row with pills
        for r in range(len(grid) - 1, -1, -1):
            row_has_pills = False
            # Iterate columns from right to left to find the last pill in this row
            for c in range(len(grid[r]) - 1, -1, -1):
                if grid[r][c] is not None:
                    bottom_right_cell = (r, c)
                    row_has_pills = True
                    break
            
            # If we found a pill in this row (starting from bottom), that's our target
            if row_has_pills:
                break
    
    # Calculate column grid lines
    col_lines = []
    
    if len(col_ids) > 0:
        # Left edge: close to leftmost pills
        first_col_boxes = []
        for r in range(len(grid)):
            if grid[r][0] is not None:
                x, y = grid[r][0]
                idx = centers.index((x, y))
                first_col_boxes.append(boxes_xy[idx][0])  # x1

        if first_col_boxes:
            left_edge = min(first_col_boxes)
            col_lines.append(left_edge)
        
        # Calculate intermediate column lines (exactly at center between adjacent columns)
        if len(col_ids) > 1:
            for col_idx in range(len(col_ids) - 1):
                # Calculate center points between column col_idx and col_idx+1 for all rows
                center_points = []
                for row_idx in range(len(grid)):
                    if grid[row_idx][col_idx] is not None and grid[row_idx][col_idx + 1] is not None:
                        # Calculate exact center between two adjacent pills
                        center_x = (grid[row_idx][col_idx][0] + grid[row_idx][col_idx + 1][0]) / 2
                        center_points.append(center_x)
                
                if center_points:
                    # Average all center points to get the grid line position
                    grid_line_x = np.mean(center_points)
                    col_lines.append(grid_line_x)
        
        # Right edge: close to rightmost pills
        last_col = len(grid[0]) - 1
        last_col_boxes = []

        for r in range(len(grid)):
            if grid[r][last_col] is not None:
                x, y = grid[r][last_col]
                idx = centers.index((x, y))
                last_col_boxes.append(boxes_xy[idx][2])  # x2

        if last_col_boxes:
            right_edge = max(last_col_boxes)
            col_lines.append(right_edge)
    
    # Calculate row grid lines
    row_lines = []
    if len(row_ids) > 0:
        # Calculate average spacing between adjacent rows for top/bottom edges
        avg_row_spacing = None
        if len(row_ids) > 1:
            row_spacings = []
            for row_idx in range(len(grid) - 1):
                spacings = []
                for col_idx in range(len(grid[0])):
                    if grid[row_idx][col_idx] is not None and grid[row_idx + 1][col_idx] is not None:
                        spacing = grid[row_idx + 1][col_idx][1] - grid[row_idx][col_idx][1]
                        spacings.append(spacing)
                if spacings:
                    row_spacings.append(np.mean(spacings))
            
            if row_spacings:
                avg_row_spacing = np.mean(row_spacings)
        
        # Top edge: use average spacing from first row
        first_row_centers = [grid[0][c][1] for c in range(len(grid[0])) if grid[0][c] is not None]
        if first_row_centers:
            if avg_row_spacing:
                top_edge = min(first_row_centers) - avg_row_spacing / 2
            else:
                top_edge = min(first_row_centers) - 20  # Fallback margin
            row_lines.append(max(0, top_edge))
        
        # Calculate intermediate row lines (exactly at center between adjacent rows)
        if len(row_ids) > 1:
            for row_idx in range(len(grid) - 1):
                # Calculate center points between row row_idx and row_idx+1 for all columns
                center_points = []
                for col_idx in range(len(grid[0])):
                    if grid[row_idx][col_idx] is not None and grid[row_idx + 1][col_idx] is not None:
                        # Calculate exact center between two adjacent pills
                        center_y = (grid[row_idx][col_idx][1] + grid[row_idx + 1][col_idx][1]) / 2
                        center_points.append(center_y)
                
                if center_points:
                    # Average all center points to get the grid line position
                    grid_line_y = np.mean(center_points)
                    row_lines.append(grid_line_y)
        
        # Bottom edge: use average spacing from last row
        last_row_centers = [grid[-1][c][1] for c in range(len(grid[-1])) if grid[-1][c] is not None]
        if last_row_centers:
            if avg_row_spacing:
                bottom_edge = max(last_row_centers) + avg_row_spacing / 2
            else:
                bottom_edge = max(last_row_centers) + 20  # Fallback margin
            row_lines.append(min(img_shape[0], bottom_edge))
    
    return col_lines, row_lines, grid, bottom_right_cell

# Process results and draw grid
for result in prediction_results:
    # Get the original image
    img = result.orig_img.copy()
    img_shape = img.shape[:2]  # (height, width)
    
    # Collect all pill centers
    centers = []
    boxes_xy = []
    if result.boxes is not None:
        for box in result.boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            
            # Calculate center point
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)
            centers.append((center_x, center_y))
            boxes_xy.append((x1, y1, x2, y2))
    
    if len(centers) > 0:
        # Create grid
        col_lines, row_lines, grid, bottom_right_cell = create_grid(centers, img_shape ,boxes_xy)
        
        # Draw grid lines
        # Draw vertical lines (columns)
        for x in col_lines:
            x = int(x)
            cv2.line(img, (x, 0), (x, img_shape[0]), color=(0, 255, 0), thickness=2)
        
        # Draw horizontal lines (rows)
        for y in row_lines:
            y = int(y)
            cv2.line(img, (0, y), (img_shape[1], y), color=(0, 255, 0), thickness=2)
        
        # Detect and draw tray boundary
        if len(col_lines) >= 2 and len(row_lines) >= 2:
            tray_x1 = int(col_lines[0])
            tray_y1 = int(row_lines[0])
            tray_x2 = int(col_lines[-1])
            tray_y2 = int(row_lines[-1])
            
            # Draw tray boundary (Blue rectangle)
            cv2.rectangle(img, (tray_x1, tray_y1), (tray_x2, tray_y2), color=(255, 0, 0), thickness=3)
            print(f"TRAY_COORDINATES: [{tray_x1}, {tray_y1}, {tray_x2}, {tray_y2}]")

        # Highlight bottom-right pill's cell in red
        if bottom_right_cell is not None:
            row_idx, col_idx = bottom_right_cell
            # Get the cell boundaries
            if col_idx < len(col_lines) - 1 and row_idx < len(row_lines) - 1:
                x1 = int(col_lines[col_idx])
                y1 = int(row_lines[row_idx])
                x2 = int(col_lines[col_idx + 1])
                y2 = int(row_lines[row_idx + 1])
                
                # Create a red overlay with transparency
                overlay = img.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color=(255, 0, 0), thickness=-1)
                cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
                
                # Get the pill center coordinates
                pill_center = grid[row_idx][col_idx]
                print(f"Bottom-right pill at cell: Row {row_idx}, Column {col_idx}")
                print(f"Pill coordinates (X, Y): {pill_center}")
                
                # Print coordinates for servo operation [left, top, right, bottom]
                cut_coordinates = [x1, y1, x2, y2]
                print(f"CUT_COORDINATES: {cut_coordinates}")
                
                # --- SERVO CONTROL LOGIC ---
                # Calculate target center for the cutter
                target_x = (x1 + x2) / 2
                target_y = (y1 + y2) / 2
                
                # Mapping parameters (Calibrate these to your physical setup)
                # Image resolution (from output: 352x640)
                IMG_W = 640
                IMG_H = 352
                
                # Servo Range (0-180 degrees for standard servos)
                # If using continuous rotation for time t, logic would differ.
                SERVO_MIN = 0
                SERVO_MAX = 180
                
                # Map pixel coordinates to servo angles
                # Note: You might need to invert these depending on motor mounting
                servo_x_angle = np.interp(target_x, [0, IMG_W], [SERVO_MIN, SERVO_MAX])
                servo_y_angle = np.interp(target_y, [0, IMG_H], [SERVO_MIN, SERVO_MAX])
                
                print(f"SERVO TARGET: X={int(servo_x_angle)} deg, Y={int(servo_y_angle)} deg")
                
                # Example Serial Communication (Uncomment to use with Arduino)
                # import serial
                # import time
                # try:
                #     ser = serial.Serial('COM3', 9600, timeout=1)
                #     time.sleep(2) # Wait for connection
                #     command = f"X{int(servo_x_angle)}Y{int(servo_y_angle)}\n"
                #     ser.write(command.encode())
                #     print(f"Sent to Arduino: {command.strip()}")
                #     ser.close()
                # except Exception as e:
                #     print(f"Serial Error: {e}")
                # ---------------------------
        
        # Draw center dots
        for center_x, center_y in centers:
            cv2.circle(img, (center_x, center_y), radius=5, color=(0, 0, 255), thickness=-1)
        
        print(f"Detected {len(centers)} pills")
        print(f"Grid: {len(col_lines)-1} columns x {len(row_lines)-1} rows")
    else:
        print("No pills detected")
    
    # Save the image with grid
    output_path = "runs/detect/predict/pill_grid.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"Results saved to {output_path}")