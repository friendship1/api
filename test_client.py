#!/usr/bin/env python3
"""
TRT Server Test Client

Usage:
    python test_client.py --endpoint "http://gateway.com/api/proxy/ABCD1234" --token "your_token"

    # Direct server test (no proxy)
    python test_client.py --endpoint "http://localhost:3000" --no-auth
"""

import argparse
import json
import time
from typing import Dict, Any

import numpy as np
import requests


def generate_dummy_data() -> Dict[str, Any]:
    """Generate random dummy data with correct shapes for inference request."""
    return {
        "camera_image": np.random.rand(1, 1, 3, 1200, 1920).astype(np.float32).tolist(),
        "route_vectors": np.random.rand(1, 1, 19, 4).astype(np.float32).tolist(),
        "ego_speed": np.random.rand(1, 1, 1).astype(np.float32).tolist(),
        "action": np.random.rand(1, 6).astype(np.float32).tolist(),
        "history": np.random.rand(1, 1024).astype(np.float32).tolist(),
        "sample": np.random.rand(1, 512).astype(np.float32).tolist(),
    }


def send_infer_request(
    endpoint_url: str,
    access_token: str | None = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """
    Send inference request to TRT server.

    Args:
        endpoint_url: Base URL of the server (proxy endpoint or direct server)
        access_token: Bearer token for proxy authentication (optional)
        timeout: Request timeout in seconds

    Returns:
        Response data as dictionary
    """
    url = f"{endpoint_url.rstrip('/')}/infer"

    headers = {"Content-Type": "application/json"}
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"

    print("Generating dummy data...")
    start_gen = time.time()
    payload = generate_dummy_data()
    print(f"Data generation took: {time.time() - start_gen:.3f}s")

    print(f"\nSending POST request to: {url}")
    print(f"Payload shapes:")
    print(f"  camera_image: (1, 1, 3, 1200, 1920)")
    print(f"  route_vectors: (1, 1, 19, 4)")
    print(f"  ego_speed: (1, 1, 1)")
    print(f"  action: (1, 6)")
    print(f"  history: (1, 1024)")
    print(f"  sample: (1, 512)")

    start_req = time.time()
    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=timeout,
    )
    elapsed = time.time() - start_req

    print(f"\nResponse received in {elapsed:.3f}s")
    print(f"Status code: {response.status_code}")

    response.raise_for_status()
    return response.json()


def print_response(data: Dict[str, Any]) -> None:
    """Print response data with shape information."""
    print("\n" + "=" * 50)
    print("RESPONSE DATA")
    print("=" * 50)

    for key, value in data.items():
        arr = np.array(value)
        print(f"\n{key}:")
        print(f"  shape: {arr.shape}")
        print(f"  dtype: {arr.dtype}")
        print(f"  min: {arr.min():.6f}")
        print(f"  max: {arr.max():.6f}")
        print(f"  mean: {arr.mean():.6f}")


def main():
    parser = argparse.ArgumentParser(
        description="Test client for TRT inference server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # With proxy authentication
  python test_client.py --endpoint "http://gateway.com/api/proxy/ABCD1234" --token "your_token"

  # Direct server connection (no auth)
  python test_client.py --endpoint "http://localhost:3000" --no-auth

  # Custom timeout
  python test_client.py --endpoint "http://localhost:3000" --no-auth --timeout 60
        """,
    )
    parser.add_argument(
        "--endpoint",
        required=True,
        help="Server endpoint URL (proxy or direct)",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Access token for proxy authentication",
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Skip authentication (for direct server access)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Request timeout in seconds (default: 30)",
    )

    args = parser.parse_args()

    if not args.no_auth and not args.token:
        parser.error("--token is required unless --no-auth is specified")

    try:
        response_data = send_infer_request(
            endpoint_url=args.endpoint,
            access_token=args.token if not args.no_auth else None,
            timeout=args.timeout,
        )
        print_response(response_data)
        print("\nTest completed successfully!")

    except requests.exceptions.ConnectionError as e:
        print(f"\nConnection error: {e}")
        print("Check if the server is running and the endpoint URL is correct.")
        exit(1)

    except requests.exceptions.Timeout:
        print(f"\nRequest timed out after {args.timeout}s")
        print("Try increasing --timeout or check server status.")
        exit(1)

    except requests.exceptions.HTTPError as e:
        print(f"\nHTTP error: {e}")
        if e.response is not None:
            print(f"Response body: {e.response.text}")
        exit(1)

    except json.JSONDecodeError as e:
        print(f"\nFailed to parse response JSON: {e}")
        exit(1)


if __name__ == "__main__":
    main()
