
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import Response
from huggingface_hub import InferenceClient

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://aminebmn90-cmd.github.io"
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=8000)

@app.get("/")
def home():
    return {"status": "Amin AI Engine is running"}

@app.post("/generate")
def generate_video(data: VideoRequest):
    token = os.environ.get("HF_TOKEN")

    if not token:
        raise HTTPException(500, "HF_TOKEN is missing")

    try:
        client = InferenceClient(
            provider="auto",
            api_key=token
        )

        video = client.text_to_video(
            prompt=data.prompt,
            model="Wan-AI/Wan2.2-TI2V-5B"
        )

        return Response(
            content=video,
            media_type="video/mp4",
            headers={
                "Content-Disposition": "attachment; filename=amin-video.mp4"
            }
        )

    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail="Video generation failed. Check provider access and credits."
        )
