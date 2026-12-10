import argparse
import os
import huggingface_hub

def check_model_exists(model_name: str) -> bool:
    """
    Check if a model exists on Hugging Face Hub.

    Args:
        model_name (str): The name of the model to check.  
    """
    try:
        # Attempt to retrieve the model information from Hugging Face Hub
        model_info = huggingface_hub.model_info(model_name)
        return True  # Model exists
    except huggingface_hub.utils.RepositoryNotFoundError:
        return False  # Model does not exist
    except Exception as e:
        print(f"An error occurred while checking the model: {e}")
        return False  # Handle other exceptions gracefully
    
def download_model(model_name: str, local_dir: str = "./models_weights") -> str | None:
    """
    Download a model repository from Hugging Face Hub.
    """
    try:
        target_dir = os.path.join(local_dir, model_name)
        model_path = huggingface_hub.snapshot_download(
            repo_id=model_name,
            local_dir=target_dir,
        )
        return model_path
    except Exception as e:
        print(f"An error occurred while downloading the model: {e}")
        return None
    
def check_model_local(model_name: str, local_dir: str) -> bool:
    """
    Check if a model exists locally.

    Args:
        model_name (str): The name of the model to check.
        local_dir (str): The directory where the model is expected to be located.

    Returns:
        bool: True if the model exists locally, False otherwise.
    """
    import os

    # Construct the expected path for the model
    model_path = os.path.join(local_dir, model_name)
    
    # Check if the model directory exists
    return os.path.exists(model_path) and os.path.isdir(model_path)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check and download Hugging Face models locally.")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", help="Hugging Face repo_id")
    parser.add_argument("--local-dir", default="./models_weights", help="Root local weights directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    model_name = args.model
    local_dir = args.local_dir

    if check_model_exists(model_name):
        print(f"Model '{model_name}' exists on Hugging Face Hub.")
        model_path = download_model(model_name, local_dir=local_dir)
        if model_path:
            print(f"Model downloaded to: {model_path}")
        else:
            print("Failed to download the model.")
    else:
        print(f"Model '{model_name}' does not exist on Hugging Face Hub.")

    if check_model_local(model_name, local_dir):
        print(f"Model '{model_name}' exists locally in '{local_dir}'.")
    else:
        print(f"Model '{model_name}' does not exist locally in '{local_dir}'.")