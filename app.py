# backend/app.py
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from recognizer.video_face_recognizer import VideoFaceRecognizer
import tempfile
import shutil
import os

app = FastAPI()

# Setup CORS so React (localhost:5173 or 3000) can call this
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for college demo this is fine
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/api/recognize")
async def recognize_face(
    video: UploadFile = File(...),
    reference_image: UploadFile = File(...),
    tolerance: float = Form(0.6),
    frame_skip: int = Form(5),
):
    # Create a temp directory to store files
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = os.path.join(tmpdir, video.filename)
        image_path = os.path.join(tmpdir, reference_image.filename)

        # Save video
        with open(video_path, "wb") as f:
            shutil.copyfileobj(video.file, f)

        # Save image
        with open(image_path, "wb") as f:
            shutil.copyfileobj(reference_image.file, f)

        # Run recognition
        recognizer = VideoFaceRecognizer(tolerance=tolerance, frame_skip=frame_skip)
        results = recognizer.process_video(video_path, image_path, save_outputs=False)

        if results is None:
            return JSONResponse(
                status_code=400,
                content={"error": "Could not process video or reference image"},
            )

        # Shape the response to match your frontend expectations
        response = {
            "totalFrames": results["total_frames"],
            "facesDetected": results["total_faces"],
            "matches": results["matches"],
            "confidence": float(1.0 - results["avg_distance"]) if results["avg_distance"] else 0.0,
            "isMatch": results["is_person_present"],
            "matchPercentage": results["match_percentage"],
            "avgDistance": results["avg_distance"],
            "minDistance": results["min_distance"],
            "maxDistance": results["max_distance"],
            "sampleEmbedding": results.get("sample_embedding", []),
            "matchedFaces": results["matched_faces"],
        }

        return response
