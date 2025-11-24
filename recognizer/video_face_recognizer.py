# backend/recognizer/video_face_recognizer.py
import cv2
import face_recognition
import numpy as np
from pathlib import Path
import os


class VideoFaceRecognizer:
    def __init__(self, tolerance=0.6, frame_skip=5):
        """
        Initialize the face recognizer
        
        Args:
            tolerance: Lower values make matching more strict (default: 0.6)
            frame_skip: Process every Nth frame to speed up (default: 5)
        """
        self.tolerance = tolerance
        self.frame_skip = frame_skip
        self.reference_encoding = None
        self.reference_name = "reference_person"

    def load_reference_image(self, image_path: str) -> bool:
        """
        Load and encode the reference image using face_recognition's own loader
        """
        print(f"Loading reference image: {image_path}")

        try:
            image = face_recognition.load_image_file(image_path)
            print("Loaded shape:", image.shape, "dtype:", image.dtype)

            print("Detecting face with HOG model...")
            face_locations = face_recognition.face_locations(image, model="hog")

            if len(face_locations) == 0:
                print("ERROR: No faces found in reference image")
                return False

            if len(face_locations) > 1:
                print(f"WARNING: Multiple faces found ({len(face_locations)}), using first one")

            encodings = face_recognition.face_encodings(image, face_locations)
            if len(encodings) == 0:
                print("ERROR: Could not generate encoding for reference face")
                return False

            self.reference_encoding = encodings[0]
            print("✓ Reference face encoded successfully")
            print("Encoding shape:", self.reference_encoding.shape)

            return True

        except Exception as e:
            print("ERROR loading reference image:", e)
            return False

    def extract_frames(self, video_path: str, output_folder: str | None = None):
        print(f"\nExtracting frames from: {video_path}")
        video = cv2.VideoCapture(video_path)
        
        if not video.isOpened():
            print("ERROR: Could not open video")
            return []
        
        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        print(f"Video info: {total_frames} frames, {fps:.2f} FPS, {duration:.2f} seconds")
        
        frames = []
        frame_count = 0
        saved_count = 0
        
        if output_folder:
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        
        while True:
            ret, frame = video.read()
            if not ret:
                break
            
            if frame_count % self.frame_skip == 0:
                frames.append(frame)
                if output_folder:
                    frame_path = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
                    cv2.imwrite(frame_path, frame)
                saved_count += 1
            
            frame_count += 1
        
        video.release()
        print(f"Extracted {len(frames)} frames (every {self.frame_skip} frames)")
        return frames

    def detect_and_crop_faces(self, frames, output_folder: str | None = None):
        print("\nDetecting faces in frames...")
        detected_faces = []
        
        if output_folder:
            Path(output_folder).mkdir(parents=True, exist_ok=True)
        
        for idx, frame in enumerate(frames):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            
            for face_idx, face_location in enumerate(face_locations):
                top, right, bottom, left = face_location
                face_image = rgb_frame[top:bottom, left:right]
                detected_faces.append((idx, face_location, face_image))
                
                if output_folder:
                    face_path = os.path.join(output_folder, f"face_{idx}_{face_idx}.jpg")
                    face_bgr = cv2.cvtColor(face_image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(face_path, face_bgr)
        
        print(f"Detected {len(detected_faces)} faces across {len(frames)} frames")
        return detected_faces

    def generate_embeddings(self, frames, face_locations):
        print("\nGenerating face embeddings...")
        embeddings = []
        
        for frame_idx, face_loc, face_img in face_locations:
            frame = frames[frame_idx]
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_encodings = face_recognition.face_encodings(rgb_frame, [face_loc])
            
            if len(face_encodings) > 0:
                embeddings.append((frame_idx, face_encodings[0], face_img))
        
        print(f"Generated {len(embeddings)} face embeddings")
        return embeddings

    def compare_faces(self, embeddings):
        if self.reference_encoding is None:
            print("ERROR: No reference encoding loaded")
            return None
        
        print(f"\nComparing faces with reference (tolerance: {self.tolerance})...")
        
        matches = []
        distances = []
        
        for frame_idx, encoding, face_img in embeddings:
            distance = face_recognition.face_distance([self.reference_encoding], encoding)[0]
            distances.append(distance)
            is_match = distance <= self.tolerance
            
            if is_match:
                matches.append({
                    'frame_idx': frame_idx,
                    'distance': float(distance),
                    'confidence': float(1 - distance),
                })
        
        results = {
            'total_frames': len(set(f[0] for f in embeddings)) if embeddings else 0,
            'total_faces': len(embeddings),
            'matches': len(matches),
            'match_percentage': (len(matches) / len(embeddings) * 100) if embeddings else 0.0,
            'avg_distance': float(np.mean(distances)) if distances else 0.0,
            'min_distance': float(np.min(distances)) if distances else 0.0,
            'max_distance': float(np.max(distances)) if distances else 0.0,
            'matched_faces': matches,
            'is_person_present': len(matches) > 0,
        }
        
        return results

    def process_video(self, video_path: str, reference_image_path: str, save_outputs: bool = False):
        print("="*60)
        print("STARTING VIDEO FACE RECOGNITION PIPELINE")
        print("="*60)
        
        if not self.load_reference_image(reference_image_path):
            return None
        
        output_frames = "output/frames" if save_outputs else None
        frames = self.extract_frames(video_path, output_frames)
        if not frames:
            print("ERROR: No frames extracted")
            return None
        
        output_faces = "output/faces" if save_outputs else None
        face_detections = self.detect_and_crop_faces(frames, output_faces)
        if not face_detections:
            print("ERROR: No faces detected in video")
            return None
        
        embeddings = self.generate_embeddings(frames, face_detections)
        if not embeddings:
            print("ERROR: Could not generate embeddings")
            return None
        
        results = self.compare_faces(embeddings)

        # Add a sample embedding for the UI (first one or zeros)
        if embeddings:
            first_embedding = embeddings[0][1]  # (frame_idx, embedding, face_img)
            results["sample_embedding"] = [float(x) for x in first_embedding]
        else:
            results["sample_embedding"] = []

        print("Pipeline finished")
        return results
