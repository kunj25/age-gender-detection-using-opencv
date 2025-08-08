import urllib.request
import os

def download_file(url, filename):
    """Download a file from URL"""
    print(f"Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"Successfully downloaded {filename}")
        return True
    except Exception as e:
        print(f"Error downloading {filename}: {e}")
        return False

def main():
    """Download the required model files"""
    # Model URLs (these are the standard URLs for the age and gender detection models)
    models = {
        'age_net.caffemodel': 'https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/age_net.caffemodel',
        'gender_net.caffemodel': 'https://github.com/GilLevi/AgeGenderDeepLearning/raw/master/models/gender_net.caffemodel'
    }
    
    print("Downloading required model files...")
    
    for filename, url in models.items():
        if not os.path.exists(filename):
            success = download_file(url, filename)
            if not success:
                print(f"Failed to download {filename}")
                print("Please download manually from:")
                print("https://talhassner.github.io/home/publication/2015_CVPR")
        else:
            print(f"{filename} already exists")
    
    print("\nModel download complete!")
    print("You can now run the age and gender detection script.")

if __name__ == "__main__":
    main() 