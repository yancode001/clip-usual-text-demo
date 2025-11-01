"""
/* CLip visual/text model demo
 *
 * Author: Yan Deng
 * Created Date:  6/6/2D25
 * Last Modified: 6/12/2025
 *
 * file name: clip_usual_text_demo.py
 *
 * Description:
 * This program shows how use Clip
 */
"""
import os
import sys

# CRITICAL FIX for macOS OpenMP conflict
# Must be set BEFORE importing numpy/torch/faiss
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# Also set OpenMP thread settings
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import cv2
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path
from typing import List, Tuple

print("Step 1: Starting imports...")

# Import CLIP with error handling
try:
    import clip
    print(" CLIP imported successfully")
except Exception as e:
    print(f" Failed to import CLIP: {e}")
    sys.exit(1)

# Import FAISS with error handling
try:
    import faiss
    print(" FAISS imported successfully")
except Exception as e:
    print(f" Failed to import FAISS: {e}")
    print("Try: pip install faiss-cpu (instead of faiss-gpu if you don't have CUDA)")
    sys.exit(1)

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
VIDEO_DIR = Path("videos")
KEYFRAME_DIR = Path("video_keyframes")
FAISS_INDEX_PATH = Path("clip_keyframes.index")
METADATA_PATH = Path("clip_keyframes.npy")

VIDEO_DIR.mkdir(exist_ok=True)
KEYFRAME_DIR.mkdir(exist_ok=True)

print(f"Step 2: Directories created")
print(f"  Video dir: {VIDEO_DIR.absolute()}")
print(f"  Keyframe dir: {KEYFRAME_DIR.absolute()}")

# Detect device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Step 3: Using device: {device}")

# Load CLIP model with detailed error handling
print("Step 4: Loading CLIP model...")
try:
    # Force CPU if there are CUDA issues
    model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
    model.eval()
    print(f" CLIP model loaded successfully")
except RuntimeError as e:
    if "CUDA" in str(e):
        print(f"⚠️ CUDA error, falling back to CPU: {e}")
        device = "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
        model.eval()
        print(f" CLIP model loaded on CPU")
    else:
        print(f" Failed to load CLIP model: {e}")
        sys.exit(1)
except Exception as e:
    print(f" Failed to load CLIP model: {e}")
    sys.exit(1)

print("Step 5: All initialization complete!\n")

# ---------------------------------------------------------------------
# Step 1. Extract keyframes from videos
# ---------------------------------------------------------------------
def extract_keyframes(video_path: Path, interval_sec: int = 2) -> List[Path]:
    """Extracts keyframes every `interval_sec` seconds and saves as images."""
    cap = None
    try:
        print(f"  Opening video: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            print(f"   Could not open video: {video_path}")
            return []
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0 or fps is None:
            fps = 25.0
            print(f"   Invalid FPS, using default: {fps}")
        
        frame_interval = max(1, int(fps * interval_sec))
        saved_paths = []
        frame_count = 0
        saved_count = 0
        basename = video_path.stem

        print(f"  FPS: {fps}, extracting every {frame_interval} frames ({interval_sec}s)")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_count % frame_interval == 0:
                try:
                    img_name = f"{basename}_frame_{saved_count:06d}.jpg"
                    img_path = KEYFRAME_DIR / img_name
                    
                    # Use PIL to save (more stable than cv2.imwrite)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(rgb_frame)
                    pil_image.save(str(img_path), quality=95)
                    
                    saved_paths.append(img_path)
                    saved_count += 1
                except Exception as e:
                    print(f"  ⚠️ Failed to save frame {frame_count}: {e}")
            
            frame_count += 1

        print(f"   Extracted {len(saved_paths)} frames from {video_path.name}")
        return saved_paths
        
    except Exception as e:
        print(f"   Error extracting keyframes from {video_path}: {e}")
        return []
    finally:
        if cap is not None:
            cap.release()


# ---------------------------------------------------------------------
# Step 2. Compute CLIP embeddings
# ---------------------------------------------------------------------
def compute_clip_embeddings(image_paths: List[Path]) -> np.ndarray:
    """Compute normalized CLIP embeddings for given image paths."""
    if not image_paths:
        print("   No images to process")
        return np.empty((0, 512), dtype="float32")
    
    all_embeddings = []
    print(f"  Computing embeddings for {len(image_paths)} images...")

    for img_path in tqdm(image_paths, desc="  Processing"):
        try:
            # Load and preprocess image
            image = Image.open(img_path).convert("RGB")
            image_input = preprocess(image).unsqueeze(0).to(device)
            
            with torch.no_grad():
                img_emb = model.encode_image(image_input)
                img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            
            all_embeddings.append(img_emb.cpu().numpy())
        
        except Exception as e:
            print(f"   Error processing {img_path.name}: {e}")
            continue

    if not all_embeddings:
        print("   No embeddings computed")
        return np.empty((0, 512), dtype="float32")
    
    result = np.vstack(all_embeddings).astype("float32")
    print(f"  Computed {result.shape[0]} embeddings, dim={result.shape[1]}")
    return result


# ---------------------------------------------------------------------
# Step 3. Build or load FAISS index
# ---------------------------------------------------------------------
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build a FAISS index using cosine similarity (inner product)."""
    if embeddings.shape[0] == 0:
        raise ValueError("No embeddings to index")
    
    print(f"  Building FAISS index for {embeddings.shape[0]} vectors...")
    dim = embeddings.shape[1]
    
    # Make sure embeddings are float32 and C-contiguous
    embeddings = np.ascontiguousarray(embeddings.astype('float32'))
    
    # Create index
    index = faiss.IndexFlatIP(dim)
    
    # Add vectors in smaller batches to avoid issues
    batch_size = 1000
    for i in range(0, len(embeddings), batch_size):
        batch = embeddings[i:i+batch_size]
        index.add(batch)
    
    print(f"  FAISS index built: {index.ntotal} vectors")
    return index


def save_faiss_index(index: faiss.IndexFlatIP, paths: List[str]):
    """Save FAISS index and metadata."""
    try:
        print(f"  Saving FAISS index to {FAISS_INDEX_PATH}...")
        faiss.write_index(index, str(FAISS_INDEX_PATH))
        np.save(str(METADATA_PATH), np.array(paths, dtype=object))
        print(f"   Saved successfully")
    except Exception as e:
        print(f"   Error saving FAISS index: {e}")
        raise


def load_faiss_index() -> Tuple[faiss.IndexFlatIP, List[str]]:
    """Load FAISS index and metadata."""
    try:
        print(f"  Loading FAISS index from {FAISS_INDEX_PATH}...")
        index = faiss.read_index(str(FAISS_INDEX_PATH))
        paths = np.load(str(METADATA_PATH), allow_pickle=True).tolist()
        print(f"   Loaded {index.ntotal} vectors")
        return index, paths
    except Exception as e:
        print(f"   Error loading FAISS index: {e}")
        raise


# ---------------------------------------------------------------------
# Step 4. Main visual search function
# ---------------------------------------------------------------------
def clip_visual_search(query: str, top_k: int = 5) -> str:
    """Search for the top-K visually similar keyframes to a text query."""
    try:
        # Check if we need to build the index
        if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
            print("\n⚙️ Building new FAISS index from videos...\n")

            # Find all video files
            video_extensions = ['*.mp4', '*.mkv', '*.avi', '*.mov', '*.MP4', '*.MKV']
            video_files = []
            for ext in video_extensions:
                video_files.extend(VIDEO_DIR.glob(ext))
            
            if not video_files:
                return f"❌ No video files found in {VIDEO_DIR.absolute()}/\nSupported formats: mp4, mkv, avi, mov"
            
            print(f"Found {len(video_files)} video file(s):\n")
            for vf in video_files:
                print(f"  - {vf.name}")
            print()

            # Extract keyframes from all videos
            all_frames = []
            for vid in video_files:
                print(f"Processing: {vid.name}")
                frames = extract_keyframes(vid, interval_sec=2)
                all_frames.extend(frames)
                print()

            if not all_frames:
                return " No keyframes extracted from videos. Check video files are valid."
            
            print(f"Total keyframes extracted: {len(all_frames)}\n")
            
            # Compute embeddings
            print("Computing CLIP embeddings...")
            embeddings = compute_clip_embeddings(all_frames)
            
            if embeddings.shape[0] == 0:
                return " Failed to compute embeddings"
            
            # Build index
            print("\nBuilding FAISS index...")
            index = build_faiss_index(embeddings)
            save_faiss_index(index, [str(p) for p in all_frames])
            
            print(f"\n Successfully indexed {len(all_frames)} keyframes from {len(video_files)} video(s)\n")
            image_paths = [str(p) for p in all_frames]
        else:
            print("\n Loading existing FAISS index...")
            index, image_paths = load_faiss_index()
            print(f" Loaded {len(image_paths)} keyframes\n")

        if len(image_paths) == 0:
            return " No keyframes in index"

        # Encode text query
        print(f" Searching for: '{query}'\n")
        text = clip.tokenize([query]).to(device)
        
        with torch.no_grad():
            text_features = model.encode_text(text)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_emb = text_features.cpu().numpy().astype("float32")
        query_emb = np.ascontiguousarray(query_emb)

        # Perform similarity search
        actual_k = min(top_k, len(image_paths))
        scores, indices = index.search(query_emb, actual_k)
        
        top_scores = scores[0]
        top_indices = indices[0]

        # Prepare output
        results = [f" CLIP Visual Search Results for '{query}' (Top {actual_k}):\n"]
        results.append("=" * 70)
        
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), start=1):
            if idx < len(image_paths) and idx >= 0:
                path = Path(image_paths[idx])
                results.append(f"\n{rank}. {path.name}")
                results.append(f"   Similarity: {score:.4f}")
                results.append(f"   Path: {path}")

        return "\n".join(results)

    except Exception as e:
        import traceback
        error_msg = f"\n Error in visual search:\n{e}\n\nFull traceback:\n{traceback.format_exc()}"
        return error_msg


# ---------------------------------------------------------------------
# Step 5. Utility to rebuild index
# ---------------------------------------------------------------------
def rebuild_index():
    """Force rebuild of the FAISS index."""
    print("\n🗑️ Removing existing index files...")
    if FAISS_INDEX_PATH.exists():
        FAISS_INDEX_PATH.unlink()
        print(f"  Removed {FAISS_INDEX_PATH}")
    if METADATA_PATH.exists():
        METADATA_PATH.unlink()
        print(f"  Removed {METADATA_PATH}")
    print(" Ready to rebuild index on next search\n")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("CLIP Visual Search Tool")
    print("=" * 70 + "\n")
    
    # Check if videos directory exists and has files
    if not VIDEO_DIR.exists():
        print(f" Directory {VIDEO_DIR.absolute()} does not exist. Creating it...")
        VIDEO_DIR.mkdir(exist_ok=True)
        print(f" Created directory. Please add video files and run again.\n")
        sys.exit(0)
    
    # Run the search
    try:
        result = clip_visual_search("bunny in grass", top_k=5)
        print(result)
        print("\n" + "=" * 70 + "\n")
    except KeyboardInterrupt:
        print("\n\n Interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
