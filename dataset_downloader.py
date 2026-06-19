import kagglehub
import shutil
import os

def download_dataset():
    print("Downloading Gym Angles Selection dataset from Kaggle...")
    try:
        # Download latest version
        path = kagglehub.dataset_download("truongnhatquangk18dn/gym-angles-selection")
        print("Path to dataset files:", path)
        
        # Copy to local directory if it's stored in cache
        local_dir = "dataset"
        if os.path.exists(local_dir):
            shutil.rmtree(local_dir)
        
        shutil.copytree(path, local_dir)
        print(f"Dataset successfully copied to local directory: {local_dir}")
        return local_dir
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

if __name__ == "__main__":
    download_dataset()
