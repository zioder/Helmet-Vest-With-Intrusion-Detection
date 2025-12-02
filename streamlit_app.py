"""
Streamlit App for Intrusion Detection with PPE (Helmet/Vest) Checking
Supports GPU-accelerated processing for video analysis
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
from ultralytics import YOLO
from shapely.geometry import Point, Polygon
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import torch

# Page configuration
st.set_page_config(
    page_title="Intrusion & PPE Detection",
    page_icon="🦺",
    layout="wide"
)

# Constants
PPE_CLASSES = {
    'person': 0,
    'helmet': 1,
    'vest': 2
}


@st.cache_resource
def load_models(person_model_path, ppe_model_path=None):
    """Load YOLO models with GPU support."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    st.sidebar.info(f"🖥️ Using device: **{device.upper()}**")
    
    if torch.cuda.is_available():
        st.sidebar.success(f"GPU: {torch.cuda.get_device_name(0)}")
    
    person_model = YOLO(person_model_path)
    
    if ppe_model_path and ppe_model_path != person_model_path:
        ppe_model = YOLO(ppe_model_path)
    else:
        ppe_model = person_model
    
    return person_model, ppe_model, device


def extract_first_frame(video_path):
    """Extract the first frame from a video for zone selection."""
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame_rgb
    return None


def check_ppe_for_person(person_box, all_ppe_detections, confidence_threshold=0.25):
    """
    Check if a person is wearing required PPE (helmet and vest).
    Uses full-frame PPE detections and checks spatial overlap with person box.
    """
    x1, y1, x2, y2 = map(int, person_box)
    person_width = x2 - x1
    person_height = y2 - y1
    person_center_x = (x1 + x2) // 2
    
    compliance = {
        'helmet': False,
        'vest': False
    }
    
    matched_ppe = []
    
    for ppe in all_ppe_detections:
        ppe_x1, ppe_y1, ppe_x2, ppe_y2 = ppe['box']
        ppe_center_x = (ppe_x1 + ppe_x2) // 2
        ppe_center_y = (ppe_y1 + ppe_y2) // 2
        cls_id = ppe['cls_id']
        conf = ppe['conf']
        
        if conf < confidence_threshold:
            continue
        
        # Check if PPE is horizontally within person bounds (with margin)
        horizontal_margin = person_width * 0.3
        if not (x1 - horizontal_margin <= ppe_center_x <= x2 + horizontal_margin):
            continue
        
        # For helmet: should be in upper portion of person (head area)
        if cls_id == PPE_CLASSES['helmet']:
            head_region_bottom = y1 + person_height * 0.35  # Top 35% of person
            if ppe_center_y <= head_region_bottom and ppe_y1 >= y1 - person_height * 0.2:
                compliance['helmet'] = True
                matched_ppe.append(ppe)
        
        # For vest: should be in middle portion of person (torso area)
        elif cls_id == PPE_CLASSES['vest']:
            torso_top = y1 + person_height * 0.15
            torso_bottom = y1 + person_height * 0.75
            if torso_top <= ppe_center_y <= torso_bottom:
                compliance['vest'] = True
                matched_ppe.append(ppe)
    
    return compliance, matched_ppe


def detect_all_objects(frame, model, device, confidence_threshold=0.1):
    """
    Detect all objects (persons, helmets, vests) in the entire frame.
    Returns lists of person and PPE detections separately.
    """
    # Run detection on full frame
    results = model(frame, verbose=False, device=device)[0]
    
    persons = []
    ppe_items = []
    
    for box in results.boxes:
        conf = float(box.conf)
        cls_id = int(box.cls)
        
        if conf < confidence_threshold:
            continue
        
        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        detection = {
            'box': [bx1, by1, bx2, by2],
            'cls_id': cls_id,
            'conf': conf,
            'label': model.names[cls_id]
        }
        
        if cls_id == PPE_CLASSES['person']:
            persons.append(detection)
        else:
            ppe_items.append(detection)
    
    return persons, ppe_items


def detect_all_ppe(frame, ppe_model, device, confidence_threshold=0.1):
    """
    Detect all PPE (helmets, vests) in the entire frame.
    Returns list of all PPE detections.
    """
    # Run PPE detection on full frame
    ppe_results = ppe_model(frame, verbose=False, device=device)[0]
    
    all_ppe = []
    
    for box in ppe_results.boxes:
        conf = float(box.conf)
        cls_id = int(box.cls)
        
        # Skip person class - we only want helmet and vest
        if cls_id == PPE_CLASSES['person']:
            continue
        
        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        all_ppe.append({
            'box': [bx1, by1, bx2, by2],
            'cls_id': cls_id,
            'conf': conf,
            'label': ppe_model.names[cls_id]
        })
    
    return all_ppe


def process_video(video_path, polygon_points, person_model, ppe_model, device,
                  check_helmet=True, check_vest=True,
                  person_conf=0.5, ppe_conf=0.25, debug_mode=False, progress_callback=None):
    """Process video with intrusion detection and PPE compliance checking on GPU."""
    
    if not polygon_points or len(polygon_points) < 3:
        return None, {"error": "Invalid polygon"}
    
    trespass_polygon = Polygon(polygon_points)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, {"error": "Cannot open video"}
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create temp output file
    temp_output = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    output_path = temp_output.name
    temp_output.close()
    
    # Use H.264 codec for browser compatibility (avc1 or use mp4v and convert later)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_num = 0
    intrusion_frames = 0
    ppe_violations = []
    stats = {
        'total_frames': frame_count,
        'intrusion_frames': 0,
        'helmet_violations': 0,
        'vest_violations': 0,
        'total_persons_in_zone': 0
    }
    
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        frame_num += 1
        
        if progress_callback:
            progress_callback(frame_num / frame_count)
        
        # Draw polygon
        pts = np.array(polygon_points, dtype=np.int32)
        cv2.polylines(frame, [pts], True, (0, 0, 255), 3)
        
        # Add semi-transparent overlay for restricted zone
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 255))
        frame = cv2.addWeighted(overlay, 0.1, frame, 0.9, 0)
        
        cv2.putText(frame, "RESTRICTED ZONE",
                   (polygon_points[0][0], polygon_points[0][1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Detect ALL objects (person, helmet, vest) in a single inference call
        persons, all_ppe_detections = detect_all_objects(frame, ppe_model, device, confidence_threshold=0.1)
        
        # If no persons detected, use vest detections to infer person positions
        # (vest bottom + offset = estimated feet position)
        if len(persons) == 0:
            for ppe in all_ppe_detections:
                if ppe['label'] == 'vest' and ppe['conf'] >= ppe_conf:
                    vx1, vy1, vx2, vy2 = ppe['box']
                    vest_height = vy2 - vy1
                    # Estimate person box from vest (vest is roughly middle 40% of person height)
                    estimated_person_height = vest_height * 2.5
                    estimated_feet_y = vy2 + vest_height * 0.8  # Feet below vest
                    estimated_top_y = int(vy1 - vest_height * 0.7)  # Head above vest
                    
                    persons.append({
                        'box': [vx1, max(0, estimated_top_y), vx2, min(height, int(estimated_feet_y))],
                        'cls_id': PPE_CLASSES['person'],
                        'conf': ppe['conf'],
                        'label': 'person',
                        'estimated': True  # Flag that this is estimated from vest
                    })
        
        # Draw all PPE boxes on frame (helmet and vest for everyone)
        for ppe in all_ppe_detections:
            px1, py1, px2, py2 = ppe['box']
            p_conf = ppe['conf']
            p_label = ppe['label']
            
            if p_conf < ppe_conf:
                continue
            
            if p_label == 'helmet':
                ppe_color = (0, 255, 0)  # Green for helmet
            elif p_label == 'vest':
                ppe_color = (255, 0, 0)  # Blue for vest
            else:
                ppe_color = (255, 255, 0)  # Cyan for others
            
            cv2.rectangle(frame, (px1, py1), (px2, py2), ppe_color, 2)
            cv2.putText(frame, f"{p_label}:{p_conf:.2f}", (px1, py1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, ppe_color, 2)
        
        current_intrusion = False
        
        # Process each detected person
        for person in persons:
            conf = person['conf']
            # Use lower threshold for estimated persons from vests
            min_conf = person_conf * 0.5 if person.get('estimated', False) else person_conf
            if conf < min_conf:
                continue
            
            x1, y1, x2, y2 = person['box']
            feet_x = (x1 + x2) // 2
            feet_y = y2  # Bottom of bounding box = feet position
            
            # Debug: Draw feet position for all persons (yellow dot)
            cv2.circle(frame, (feet_x, feet_y), 6, (0, 255, 255), -1)
            
            point = Point(feet_x, feet_y)
            in_zone = trespass_polygon.contains(point)
            
            if in_zone:
                current_intrusion = True
                stats['total_persons_in_zone'] += 1
                
                # INTRUSION DETECTED - Draw RED rectangle around person
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                
                # Draw feet position marker (red)
                cv2.circle(frame, (feet_x, feet_y), 8, (0, 0, 255), -1)
                
                # Check PPE compliance using full-frame detections
                ppe_status, matched_ppe = check_ppe_for_person(
                    [x1, y1, x2, y2], all_ppe_detections, ppe_conf
                )

                # Build label text
                label_parts = ["INTRUDER"]
                
                if check_helmet and not ppe_status['helmet']:
                    label_parts.append("NO HELMET")
                    stats['helmet_violations'] += 1
                
                if check_vest and not ppe_status['vest']:
                    label_parts.append("NO VEST")
                    stats['vest_violations'] += 1
                
                # Create label
                if len(label_parts) > 1:
                    label = f"{label_parts[0]}: {', '.join(label_parts[1:])}"
                    ppe_violations.append({
                        'frame': frame_num,
                        'violations': label_parts[1:]
                    })
                else:
                    label = f"INTRUDER ({conf:.2f})"
                
                # Draw label background and text
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - label_size[1] - 10),
                            (x1 + label_size[0] + 10, y1), (0, 0, 255), -1)
                cv2.putText(frame, label, (x1 + 5, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            else:
                # Person outside zone - just show green marker at feet
                cv2.circle(frame, (feet_x, feet_y), 5, (0, 255, 0), -1)
        
        if current_intrusion:
            intrusion_frames += 1
            # Draw large red warning banner
            cv2.rectangle(frame, (0, 0), (width, 80), (0, 0, 200), -1)
            cv2.putText(frame, "!!! INTRUSION DETECTED !!!",
                       (width // 6, 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 3)
        
        out.write(frame)
    
    cap.release()
    out.release()
    
    # Convert to H.264 for browser compatibility
    converted_path = convert_to_h264(output_path)
    if converted_path != output_path:
        os.unlink(output_path)  # Remove original mp4v file
        output_path = converted_path
    
    stats['intrusion_frames'] = intrusion_frames
    stats['violations'] = ppe_violations
    
    return output_path, stats


def convert_to_h264(input_path):
    """Convert video to H.264 codec for browser compatibility using ffmpeg."""
    import subprocess
    import shutil
    
    # Check if ffmpeg is available
    if shutil.which('ffmpeg') is None:
        # ffmpeg not available, return original path
        return input_path
    
    output_path = input_path.replace('.mp4', '_h264.mp4')
    
    try:
        # Convert using ffmpeg with H.264 codec
        cmd = [
            'ffmpeg', '-y', '-i', input_path,
            '-c:v', 'libx264', '-preset', 'fast',
            '-crf', '23', '-c:a', 'aac',
            '-movflags', '+faststart',
            output_path
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return output_path
    except (subprocess.CalledProcessError, FileNotFoundError):
        # If conversion fails, return original
        return input_path


def canvas_to_polygon(canvas_result, scale_x, scale_y):
    """Convert canvas drawing to polygon points scaled to original image size."""
    if canvas_result.json_data is None:
        return []
    
    objects = canvas_result.json_data.get("objects", [])
    
    for obj in objects:
        if obj.get("type") == "polygon" or obj.get("type") == "path":
            # Handle polygon type
            if "path" in obj:
                points = []
                for cmd in obj["path"]:
                    if len(cmd) >= 3 and cmd[0] in ["M", "L"]:
                        x = int(cmd[1] * scale_x)
                        y = int(cmd[2] * scale_y)
                        points.append([x, y])
                if points:
                    return points
    
    return []


def main():
    st.title("🦺 Intrusion & PPE Detection System")
    st.markdown("Upload a video, select a restricted zone, and detect intrusions with PPE compliance checking.")
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Use the NEW trained model for person, helmet, vest detection (single unified model)
    # Check for best available model
    model_paths = [
        "runs/detect/ppe_train/weights/best.pt",  # New training
        "runs/detect/ppe_train/weights/last.pt",  # Last checkpoint
        "runs/detect/train2/weights/best.pt",     # Old training (fallback)
    ]
    
    ppe_model_path = None
    for path in model_paths:
        if Path(path).exists():
            ppe_model_path = path
            break
    
    if ppe_model_path is None:
        st.error("No trained PPE model found! Please train the model first using train.py")
        return
    
    st.sidebar.success(f"📦 Model: `{ppe_model_path}`")
    
    # Detection settings
    st.sidebar.subheader("Detection Settings")
    person_conf = st.sidebar.slider("Person Confidence", 0.1, 1.0, 0.5, 0.05)
    ppe_conf = st.sidebar.slider("PPE Confidence", 0.1, 1.0, 0.25, 0.05)
    
    # PPE checks
    st.sidebar.subheader("PPE Requirements")
    check_helmet = st.sidebar.checkbox("Check Helmet", value=True)
    check_vest = st.sidebar.checkbox("Check Vest", value=True)
    
    # Load models - use single unified model for everything
    try:
        person_model, ppe_model, device = load_models(ppe_model_path, ppe_model_path)
    except Exception as e:
        st.error(f"Error loading models: {e}")
        st.info("Please ensure the model files exist in the specified paths.")
        return
    
    # Initialize session state
    if 'polygon_points' not in st.session_state:
        st.session_state.polygon_points = []
    if 'video_path' not in st.session_state:
        st.session_state.video_path = None
    if 'first_frame' not in st.session_state:
        st.session_state.first_frame = None
    if 'processed' not in st.session_state:
        st.session_state.processed = False
    
    # Step 1: Video Upload
    st.header("📹 Step 1: Upload Video")
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload the video you want to analyze for intrusions and PPE compliance"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_video = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        temp_video.write(uploaded_file.read())
        temp_video.close()
        st.session_state.video_path = temp_video.name
        
        # Extract first frame
        first_frame = extract_first_frame(st.session_state.video_path)
        if first_frame is not None:
            st.session_state.first_frame = first_frame
            st.success("✅ Video uploaded successfully!")
        else:
            st.error("Failed to extract frame from video")
            return
    
    # Step 2: Zone Selection
    if st.session_state.first_frame is not None:
        st.header("🎯 Step 2: Select Restricted Zone")
        st.markdown("**Draw a polygon** on the frame below to define the restricted zone.")
        st.info("💡 Click to add points. Double-click to close the polygon.")
        
        frame = st.session_state.first_frame
        orig_h, orig_w = frame.shape[:2]
        
        # Scale image for canvas (max width 800px for better UX)
        max_canvas_width = 800
        scale = min(1.0, max_canvas_width / orig_w)
        canvas_width = int(orig_w * scale)
        canvas_height = int(orig_h * scale)
        
        # Resize frame for canvas
        frame_resized = cv2.resize(frame, (canvas_width, canvas_height))
        frame_pil = Image.fromarray(frame_resized)
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Drawing canvas
            canvas_result = st_canvas(
                fill_color="rgba(255, 0, 0, 0.2)",
                stroke_width=3,
                stroke_color="#FF0000",
                background_image=frame_pil,
                drawing_mode="polygon",
                key="canvas",
                height=canvas_height,
                width=canvas_width,
            )
        
        with col2:
            st.subheader("Zone Points")
            
            if canvas_result.json_data is not None:
                objects = canvas_result.json_data.get("objects", [])
                if objects:
                    # Get the last polygon drawn
                    for obj in reversed(objects):
                        if obj.get("type") == "path":
                            path = obj.get("path", [])
                            points = []
                            for cmd in path:
                                if len(cmd) >= 3 and cmd[0] in ["M", "L"]:
                                    # Scale back to original image coordinates
                                    x = int(cmd[1] / scale)
                                    y = int(cmd[2] / scale)
                                    points.append([x, y])
                            
                            if len(points) >= 3:
                                st.session_state.polygon_points = points
                                st.success(f"✅ Zone defined with {len(points)} points")
                                
                                for i, (x, y) in enumerate(points):
                                    st.text(f"P{i+1}: ({x}, {y})")
                            break
            
            if st.button("🗑️ Clear Zone"):
                st.session_state.polygon_points = []
                st.rerun()
    
    # Step 3: Process Video
    if st.session_state.polygon_points and st.session_state.video_path:
        st.header("🎬 Step 3: Process Video")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Zone Points:**", st.session_state.polygon_points[:3], "...")
        with col2:
            st.write(f"**Checks:** Helmet={check_helmet}, Vest={check_vest}")
        
        if st.button("🚀 Start Processing", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(progress):
                progress_bar.progress(progress)
                status_text.text(f"Processing: {int(progress * 100)}%")
            
            with st.spinner("Processing video on GPU..."):
                output_path, stats = process_video(
                    video_path=st.session_state.video_path,
                    polygon_points=st.session_state.polygon_points,
                    person_model=person_model,
                    ppe_model=ppe_model,
                    device=device,
                    check_helmet=check_helmet,
                    check_vest=check_vest,
                    person_conf=person_conf,
                    ppe_conf=ppe_conf,
                    progress_callback=update_progress
                )
            
            progress_bar.progress(1.0)
            status_text.text("Processing complete!")
            
            if output_path and "error" not in stats:
                st.session_state.processed = True
                st.session_state.output_path = output_path
                st.session_state.stats = stats
                st.success("✅ Video processed successfully!")
            else:
                st.error(f"Processing failed: {stats.get('error', 'Unknown error')}")
    
    # Step 4: Results
    if st.session_state.get('processed', False):
        st.header("📊 Step 4: Results")
        
        stats = st.session_state.stats
        
        # Display statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Frames", stats['total_frames'])
        with col2:
            st.metric("Intrusion Frames", stats['intrusion_frames'])
        with col3:
            st.metric("Helmet Violations", stats['helmet_violations'])
        with col4:
            st.metric("Vest Violations", stats['vest_violations'])
        
        # Additional stats
        st.subheader("📈 Summary")
        intrusion_pct = (stats['intrusion_frames'] / stats['total_frames']) * 100 if stats['total_frames'] > 0 else 0
        st.write(f"- **Intrusion Rate:** {intrusion_pct:.1f}% of frames")
        st.write(f"- **Total Persons Detected in Zone:** {stats['total_persons_in_zone']}")
        st.write(f"- **Total Violations:** {len(stats['violations'])}")
        
        # Display output video
        st.subheader("🎥 Processed Video")
        
        # Convert video to compatible format for Streamlit
        output_path = st.session_state.output_path
        
        # Read and display video
        with open(output_path, 'rb') as video_file:
            video_bytes = video_file.read()
            st.video(video_bytes)
        
        # Download button
        st.download_button(
            label="📥 Download Processed Video",
            data=video_bytes,
            file_name="processed_intrusion_ppe.mp4",
            mime="video/mp4"
        )
        
        # Violation details
        if stats['violations']:
            st.subheader("⚠️ Violation Details")
            
            with st.expander("View All Violations"):
                for v in stats['violations'][:50]:  # Limit to first 50
                    st.write(f"Frame {v['frame']}: {', '.join(v['violations'])}")
                
                if len(stats['violations']) > 50:
                    st.info(f"... and {len(stats['violations']) - 50} more violations")


if __name__ == "__main__":
    main()
