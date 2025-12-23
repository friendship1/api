import os
import threading
import queue
from typing import List, Optional, Dict, Any

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import pycuda.driver as cuda
import tensorrt as trt


# =========================
# Configuration
# =========================

# TensorRT engine path (can be overridden with environment variable)
ENGINE_PATH = os.environ.get("TRT_ENGINE_PATH", "")

# TensorRT logger level
TRT_LOG_LEVEL = trt.Logger.INFO

# GPU device index
CUDA_DEVICE_INDEX = int(os.environ.get("CUDA_DEVICE_INDEX", "0"))

# Server port
SERVER_PORT = int(os.environ.get("SERVER_PORT", "3000"))


# =========================
# Request/Response model definitions (FastAPI / Pydantic)
# =========================

class InferRequest(BaseModel):
    camera_image: List[List[List[List[List[float]]]]]  # (1, 1, 3, 1200, 1920)
    route_vectors: List[List[List[List[float]]]]       # (1, 1, 19, 4)
    ego_speed: List[List[List[float]]]                 # (1, 1, 1)
    action: List[List[float]]                          # (1, 6)
    history: List[List[float]]                         # (1, 1024)
    sample: List[List[float]]                          # (1, 512)


class InferResponse(BaseModel):
    action: List[List[List[float]]]            # (1, 1, 6)
    path: List[List[List[float]]]              # (1, 1, 10)
    history: List[List[float]]                 # (1, 1024)
    sample: List[List[float]]                  # (1, 512)


# =========================
# Job and Worker definitions
# =========================

class InferenceJob:
    def __init__(self, payload: InferRequest):
        self.payload = payload
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.done = threading.Event()


# =========================
# TensorRT Runner
# =========================

class TrtRunner:
    """
    Inference runner for serial processing based on single CUDA context 
    + single TensorRT IExecutionContext.
    """
    def __init__(self, engine_path: str):
        self.logger = trt.Logger(TRT_LOG_LEVEL)
        self.engine_path = engine_path

        # Load TensorRT engine
        self.engine = self._load_engine(engine_path)
        self.context = self.engine.create_execution_context()

        # Device buffers (lazy allocation approach)
        self.d_image = None
        self.d_route = None
        self.d_speed = None
        self.d_action_in = None
        self.d_history_in = None
        self.d_sample_in = None

        self.d_action_out = None
        self.d_path_out = None
        self.d_history_out = None
        self.d_sample_out = None

        # Record current buffer sizes (to determine if realloc is needed)
        self.image_bytes = 0
        self.route_bytes = 0
        self.speed_bytes = 0
        self.action_in_bytes = 0
        self.history_in_bytes = 0
        self.sample_in_bytes = 0

        # Assume outputs have fixed sizes (based on your code)
        self.action_shape = (1, 1, 6)
        self.path_shape = (1, 1, 10)
        self.history_shape = (1, 1024)
        self.sample_shape = (1, 512)

        self.action_bytes = int(np.prod(self.action_shape) * 4)
        self.path_bytes = int(np.prod(self.path_shape) * 4)
        self.history_bytes = int(np.prod(self.history_shape) * 4)
        self.sample_bytes = int(np.prod(self.sample_shape) * 4)

        # Allocate fixed output buffers
        self.d_action_out = cuda.mem_alloc(self.action_bytes)
        self.d_path_out = cuda.mem_alloc(self.path_bytes)
        self.d_history_out = cuda.mem_alloc(self.history_bytes)
        self.d_sample_out = cuda.mem_alloc(self.sample_bytes)

        # Host output buffers
        self.h_action = np.zeros(self.action_shape, dtype=np.float32)
        self.h_path = np.zeros(self.path_shape, dtype=np.float32)
        self.h_history = np.zeros(self.history_shape, dtype=np.float32)
        self.h_sample = np.zeros(self.sample_shape, dtype=np.float32)

    def _load_engine(self, engine_path: str) -> trt.ICudaEngine:
        if not os.path.exists(engine_path):
            raise FileNotFoundError(f"Engine file not found: {engine_path}")

        with open(engine_path, "rb") as f:
            engine_data = f.read()

        runtime = trt.Runtime(self.logger)
        engine = runtime.deserialize_cuda_engine(engine_data)
        if engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        return engine

    def _ensure_input_buffers(self, image: np.ndarray, route: np.ndarray,
                              speed: np.ndarray, action_in: np.ndarray,
                              history_in: np.ndarray, sample_in: np.ndarray):
        """
        Reallocate device buffers accordingly if input size changes.
        (Usually input size is fixed, so allocated only once initially)
        """
        # image
        nbytes = image.nbytes
        if self.d_image is None or nbytes != self.image_bytes:
            self.d_image = cuda.mem_alloc(nbytes)
            self.image_bytes = nbytes

        # route
        nbytes = route.nbytes
        if self.d_route is None or nbytes != self.route_bytes:
            self.d_route = cuda.mem_alloc(nbytes)
            self.route_bytes = nbytes

        # speed
        nbytes = speed.nbytes
        if self.d_speed is None or nbytes != self.speed_bytes:
            self.d_speed = cuda.mem_alloc(nbytes)
            self.speed_bytes = nbytes

        # action_in
        nbytes = action_in.nbytes
        if self.d_action_in is None or nbytes != self.action_in_bytes:
            self.d_action_in = cuda.mem_alloc(nbytes)
            self.action_in_bytes = nbytes

        # history_in
        nbytes = history_in.nbytes
        if self.d_history_in is None or nbytes != self.history_in_bytes:
            self.d_history_in = cuda.mem_alloc(nbytes)
            self.history_in_bytes = nbytes

        # sample_in
        nbytes = sample_in.nbytes
        if self.d_sample_in is None or nbytes != self.sample_in_bytes:
            self.d_sample_in = cuda.mem_alloc(nbytes)
            self.sample_in_bytes = nbytes

    def infer(self, req: InferRequest) -> Dict[str, Any]:
        """
        Synchronous inference for a single request.
        Assumed to be called only from worker thread.
        """
        # ---------- 1) Convert request -> numpy ----------
        # camera_image: (1, 1, 3, 1200, 1920)
        image = np.asarray(req.camera_image, dtype=np.float32)
        if image.shape != (1, 1, 3, 1200, 1920):
            raise ValueError(f"camera_image must be (1,1,3,1200,1920), got {image.shape}")

        # route_vectors: (1, 1, 19, 4)
        route = np.asarray(req.route_vectors, dtype=np.float32)
        if route.shape != (1, 1, 19, 4):
            raise ValueError(f"route_vectors must be (1,1,19,4), got {route.shape}")

        # ego_speed: (1, 1, 1)
        speed = np.asarray(req.ego_speed, dtype=np.float32)
        if speed.shape != (1, 1, 1):
            raise ValueError(f"ego_speed must be (1,1,1), got {speed.shape}")

        # action_in: (1, 6)
        action_in = np.asarray(req.action, dtype=np.float32)
        if action_in.shape != (1, 6):
            raise ValueError(f"action must be shape (1,6), got {action_in.shape}")

        # history_in: (1, 1024)
        history_in = np.asarray(req.history, dtype=np.float32)
        if history_in.shape != self.history_shape:
            raise ValueError(
                f"history must be shape {self.history_shape}, got {history_in.shape}"
            )

        # sample_in: (1, 512)
        sample_in = np.asarray(req.sample, dtype=np.float32)
        if sample_in.shape != self.sample_shape:
            raise ValueError(
                f"sample must be shape {self.sample_shape}, got {sample_in.shape}"
            )

        # Check input buffer size and reallocate if necessary
        self._ensure_input_buffers(image, route, speed, action_in,
                                   history_in, sample_in)

        # ---------- 2) Copy host -> device ----------
        cuda.memcpy_htod(self.d_image, image)
        cuda.memcpy_htod(self.d_route, route)
        cuda.memcpy_htod(self.d_speed, speed)
        cuda.memcpy_htod(self.d_action_in, action_in)
        cuda.memcpy_htod(self.d_history_in, history_in)
        cuda.memcpy_htod(self.d_sample_in, sample_in)

        # ---------- 3) Set tensor addresses (TensorRT 10.x API) ----------
        self.context.set_tensor_address("image", int(self.d_image))
        self.context.set_tensor_address("route", int(self.d_route))
        self.context.set_tensor_address("speed", int(self.d_speed))
        self.context.set_tensor_address("action_input", int(self.d_action_in))
        self.context.set_tensor_address("history_input", int(self.d_history_in))
        self.context.set_tensor_address("sample_input", int(self.d_sample_in))
        self.context.set_tensor_address("action_output", int(self.d_action_out))
        self.context.set_tensor_address("path_output", int(self.d_path_out))
        self.context.set_tensor_address("history_output", int(self.d_history_out))
        self.context.set_tensor_address("sample_output", int(self.d_sample_out))

        # ---------- 4) Execute TensorRT ----------
        ok = self.context.execute_async_v3(0)  # stream=0 (default stream)
        cuda.Context.synchronize()  # Wait for completion
        
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        # ---------- 5) Copy device -> host ----------
        cuda.memcpy_dtoh(self.h_action, self.d_action_out)
        cuda.memcpy_dtoh(self.h_path, self.d_path_out)
        cuda.memcpy_dtoh(self.h_history, self.d_history_out)
        cuda.memcpy_dtoh(self.h_sample, self.d_sample_out)

        # ---------- 6) Return result (JSON serializable format) ----------
        return {
            "action": self.h_action.astype(float).tolist(),
            "path": self.h_path.astype(float).tolist(),
            "history": self.h_history.astype(float).tolist(),
            "sample": self.h_sample.astype(float).tolist(),
        }


# =========================
# Global: job queue & worker & runner
# =========================

job_queue: "queue.Queue[InferenceJob]" = queue.Queue()
runner_ready = threading.Event()
runner_init_error: Optional[str] = None
trt_runner: Optional[TrtRunner] = None


def trt_worker(engine_path: str):
    """
    Worker that creates CUDA context within this thread 
    and executes TensorRT inference by pulling jobs from the queue one by one.
    """
    global trt_runner, runner_init_error

    try:
        # Initialize CUDA and create context
        cuda.init()
        dev = cuda.Device(CUDA_DEVICE_INDEX)
        ctx = dev.make_context()
    except Exception as e:
        runner_init_error = f"Failed to init CUDA: {e}"
        runner_ready.set()
        return

    try:
        try:
            trt_runner = TrtRunner(engine_path)
            runner_ready.set()
        except Exception as e:
            runner_init_error = f"Failed to init TrtRunner: {e}"
            runner_ready.set()
            return

        # job loop
        while True:
            job: InferenceJob = job_queue.get()
            if job is None:
                # Termination signal
                break

            try:
                result = trt_runner.infer(job.payload)
                job.result = result
            except Exception as e:
                job.error = str(e)
            finally:
                job.done.set()

    finally:
        # Clean up context
        ctx.pop()


# =========================
# FastAPI app definition
# =========================

app = FastAPI(title="TensorRT Inference Server", version="1.0.0")


@app.on_event("startup")
def on_startup():
    """
    Run worker thread on server startup.
    """
    worker_thread = threading.Thread(
        target=trt_worker,
        args=(ENGINE_PATH,),
        daemon=True,
    )
    worker_thread.start()


@app.post("/infer", response_model=InferResponse)
def infer(request: InferRequest):
    """
    Single inference request endpoint.
    - Put request into job_queue
    - Execute TensorRT sequentially in worker thread
    """

    # Check runner initialization status
    if not runner_ready.is_set():
        # Still initializing
        raise HTTPException(status_code=503, detail="Inference engine is initializing. Try again later.")

    if runner_init_error is not None:
        raise HTTPException(status_code=500, detail=f"Inference engine init failed: {runner_init_error}")

    # Create job
    job = InferenceJob(request)
    job_queue.put(job)

    finished = job.done.wait(timeout=20.0) # adjust timeout according to situation
    if not finished:
        raise HTTPException(status_code=504, detail="Inference timeout")

    if job.error is not None:
        raise HTTPException(status_code=500, detail=f"Inference error: {job.error}")

    # job.result is in dict[str, Any] format
    return InferResponse(**job.result)


# =========================
# Entry point for local execution
# =========================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "trt_server:app",  # filename:app
        host="0.0.0.0",
        port=SERVER_PORT,
        reload=False,
    )
