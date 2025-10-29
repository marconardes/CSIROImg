"""Quick sanity check to confirm CUDA availability inside the local env."""

import torch


def main() -> None:
    print(f"torch version: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"cuda available: {cuda_available}")
    if not cuda_available:
        raise SystemExit("CUDA not detected. Check drivers / torch install.")

    print(f"device count: {torch.cuda.device_count()}")
    print(f"device name: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
